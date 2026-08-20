"""
Works against any OpenAI-compatible chat-completions endpoint:
    * OpenRouter  (default; needs OPENROUTER_API_KEY)
    * Local vLLM / TensorRT-LLM / TGI / Ollama / SGLang     (--base-url http://localhost:8000/v1)
    * Anything else OpenAI-compatible

Pipeline (one LLM call per row, no blocking step):
    For each test row, build a single prompt listing all N items
    (title / description / brand / price / colours) and ask the LLM
    "are any two of these the SAME product (size doesn't matter)?".
    Map "yes" -> 1, otherwise 0.

Multi-mode in one invocation:
    Pass --modes none low to run the same model under BOTH non-thinking
    and thinking-with-low-effort, with metrics from both stacked into the
    output CSV (one row per (run, mode) pair). Caches are namespaced per
    mode so the two never collide.

Reasoning mode encoding (sent to the server):
    none    -> {"reasoning": {"enabled": false}}
    minimal -> {"reasoning": {"effort": "minimal"}}
    low     -> {"reasoning": {"effort": "low"}}
    medium  -> {"reasoning": {"effort": "medium"}}
    high    -> {"reasoning": {"effort": "high"}}

Defaults are tuned for the paper:
    --model     google/gemma-4-26b-a4b-it
    --modes     none low
    --n-runs    10
    --workers   8 against OpenRouter, 64 against a local server

Usage:
    # OpenRouter
    export OPENROUTER_API_KEY=sk-or-v1-...
    .venv/bin/python scripts/llm_baseline.py \\
        --model google/gemma-4-26b-a4b-it --modes none low --n-runs 10

    # Self-hosted (see docs/self_hosted_gemma4.md)
    .venv/bin/python scripts/llm_baseline.py \\
        --base-url http://localhost:8000/v1 \\
        --model google/gemma-4-26b-a4b-it --modes none low --n-runs 10 --workers 64
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from openai import APIStatusError, AuthenticationError, OpenAI
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from tqdm import tqdm

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
DATA_DIR = Path("data_raw")
ITEMS_TEST_CSV = DATA_DIR / "items_test.csv"
LABEL_COL = "label"
BASE_SEED = 42
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Default sampling temperature when multiple LLM runs are requested. With
# temperature=0 most providers still vary slightly (MoE routing, batching)
# but the variance is too small to be meaningful, so we nudge it up.
DEFAULT_MULTIRUN_TEMPERATURE = 0.3

GROUP_SIZES = list(range(5, 11))
RUNS = [
    {"name": f"size_{n}", "group_size": n, "test_csv": DATA_DIR / f"groups_{n}.csv"}
    for n in GROUP_SIZES
] + [
    {"name": "hard_5",     "group_size": 5, "test_csv": DATA_DIR / "groups_hard_5.csv"},
    {"name": "category_5", "group_size": 5, "test_csv": DATA_DIR / "groups_category_5.csv"},
]

# Auth / out-of-credits errors -> abort run cleanly.
_FATAL_STATUS_CODES = {401, 402, 403}

REASONING_MODES = ("none", "minimal", "low", "medium", "high")


class FatalLLMError(Exception):
    """Raised on auth / insufficient-credit errors so the run aborts cleanly."""


# Logging: keep our own progress on screen (tqdm + WARNINGs), but silence the
# openai/httpx INFO chatter that prints every HTTP 200.
logging.basicConfig(
    format="%(asctime)s : %(levelname)s : %(name)s : %(message)s",
    level=logging.INFO,
)
for noisy in ("openai", "httpx", "httpcore", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
logger = logging.getLogger("llm_baseline")


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def _truncate(s: str, n: int = 600) -> str:
    s = "" if s is None else str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def build_item_metadata() -> dict[int, str]:
    """itemId -> compact text record drawn from data_raw/items_test.csv."""
    if not ITEMS_TEST_CSV.exists():
        raise FileNotFoundError(
            f"Missing {ITEMS_TEST_CSV}. Expected raw items in data_raw/items_test.csv."
        )
    df = pd.read_csv(ITEMS_TEST_CSV)
    for c in ("title", "description", "colorTagIdsString", "brandEditionTagId", "price", "geo"):
        if c in df.columns:
            df[c] = df[c].fillna("")

    meta: dict[int, str] = {}
    for row in df.itertuples(index=False):
        rec = (
            f"Title: {_truncate(getattr(row, 'title', ''))}\n"
            f"Description: {_truncate(getattr(row, 'description', ''))}\n"
            f"Brand: {getattr(row, 'brandEditionTagId', '')}\n"
            f"Price: {getattr(row, 'price', '')}\n"
            f"Colors: {getattr(row, 'colorTagIdsString', '')}\n"
            f"Geo: {getattr(row, 'geo', '')}"
        )
        meta[int(row.itemId)] = rec
    return meta


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = (
    "You decide whether a list of product listings contains a duplicate. "
    "Two listings are 'the same product' if they share brand, model, colour, "
    "etc.; size does NOT matter. Respond with ONLY 'Yes' or 'No'."
)


def build_user_prompt(item_texts: list[str]) -> str:
    blocks = "\n\n".join(f"Product {i + 1}:\n{t}" for i, t in enumerate(item_texts))
    return (
        f"You are given {len(item_texts)} product listings.\n\n"
        f"{blocks}\n\n"
        "Are any TWO of these listings the SAME product (same brand, model, "
        "colour, etc.; size does not matter)? Respond ONLY 'Yes' or 'No'."
    )


# --------------------------------------------------------------------------- #
# LLM call
# --------------------------------------------------------------------------- #
def _is_fatal(exc: Exception) -> bool:
    if isinstance(exc, AuthenticationError):
        return True
    if isinstance(exc, APIStatusError) and getattr(exc, "status_code", None) in _FATAL_STATUS_CODES:
        return True
    return False


def _reasoning_payload(mode: str) -> dict:
    """Map a friendly mode name to the OpenAI/OpenRouter `reasoning` payload."""
    if mode == "none":
        return {"reasoning": {"enabled": False}}
    if mode in ("minimal", "low", "medium", "high"):
        return {"reasoning": {"effort": mode}}
    raise ValueError(f"unknown reasoning mode: {mode!r}")


def query_llm(client: OpenAI, model: str, item_texts: list[str],
              mode: str,
              temperature: float = 0.0,
              seed: int | None = None,
              max_retries: int = 4) -> int:
    """Return 1 for 'yes', 0 for 'no'. Raises FatalLLMError on auth / 402."""
    extra_body: dict = _reasoning_payload(mode)
    # For OpenRouter-hosted models, requiring provider param support stops
    # silent fallback to a provider that ignores `reasoning`. Harmless when
    # talking to a local server (extra_body keys it doesn't know are ignored).
    extra_body["provider"] = {"require_parameters": True}

    kwargs: dict = {}
    if seed is not None:
        kwargs["seed"] = int(seed)

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": build_user_prompt(item_texts)},
                ],
                temperature=temperature,
                max_tokens=8 if mode in ("none", "minimal") else 2048,
                extra_body=extra_body,
                **kwargs,
            )
            ans = (resp.choices[0].message.content or "").strip().lower()
            if ans.startswith("yes") or " yes" in ans[:16]:
                return 1
            return 0
        except Exception as exc:
            last_exc = exc
            if _is_fatal(exc):
                raise FatalLLMError(f"fatal LLM error: {exc}") from exc
            wait = 2 ** attempt
            logger.warning("LLM error (attempt %d/%d): %s -- sleeping %ds",
                           attempt + 1, max_retries, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"LLM failed after {max_retries} retries: {last_exc}")


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _metrics(preds: np.ndarray, labels: np.ndarray) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    try:
        auc = roc_auc_score(labels, preds)
    except ValueError:
        auc = float("nan")
    return {
        "test_accuracy":  float(accuracy_score(labels, preds)),
        "test_precision": float(precision),
        "test_recall":    float(recall),
        "test_f1":        float(f1),
        "test_roc_auc":   float(auc),
    }


def aggregate(per_run: list[dict]) -> dict:
    """Mean +/- std across independent LLM runs, NaN-safe."""
    keys = list(per_run[0].keys())
    out: dict = {}
    for k in keys:
        vals = np.array([m[k] for m in per_run], dtype=np.float64)
        out[k]            = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
        out[f"{k}_std"]   = float(np.nanstd(vals))  if np.isfinite(vals).any() else float("nan")
    return out


# --------------------------------------------------------------------------- #
# Per-run pipeline
# --------------------------------------------------------------------------- #
def score_one_pass(client: OpenAI, model: str, run: dict,
                   rows_texts: list[list[str]],
                   labels: np.ndarray,
                   workers: int, cache_file: Path,
                   mode: str,
                   temperature: float,
                   seed: int | None) -> dict:
    """One full LLM pass over a test CSV. Returns a metrics dict."""
    name = run["name"]
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    seen: dict[int, int] = {}
    if cache_file.exists():
        with cache_file.open() as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    seen[int(rec["i"])] = int(rec["pred"])
                except Exception:
                    pass
        logger.info("[%s] resumed %d cached predictions from %s",
                    name, len(seen), cache_file.name)

    preds = np.zeros(len(rows_texts), dtype=np.int64)
    todo: list[int] = []
    for i, texts in enumerate(rows_texts):
        if i in seen:
            preds[i] = seen[i]
            continue
        if not texts:  # missing-metadata row -> predict 0, but don't cache
            preds[i] = 0
            continue
        todo.append(i)

    def _work(i: int) -> tuple[int, int]:
        return i, query_llm(client, model, rows_texts[i],
                            mode=mode,
                            temperature=temperature,
                            seed=seed)

    if todo:
        cache_f = cache_file.open("a")
        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = {ex.submit(_work, i): i for i in todo}
                # Quiet tqdm bar; suppress per-row chatter from the OpenAI/httpx
                # loggers (we already silenced their INFO at module load).
                pbar = tqdm(as_completed(futures), total=len(futures),
                            desc=f"{cache_file.parent.name}/{name}",
                            mininterval=0.5, leave=False)
                for fut in pbar:
                    try:
                        i, pred = fut.result()
                    except FatalLLMError as exc:
                        logger.error("[%s] FATAL: %s -- aborting; rerun after fixing credentials/credits",
                                     name, exc)
                        for f2 in futures:
                            f2.cancel()
                        raise
                    except Exception as exc:
                        logger.warning("[%s] row %d dropped after retries: %s",
                                       name, futures[fut], exc)
                        continue
                    preds[i] = pred
                    cache_f.write(json.dumps({"i": i, "pred": int(pred)}) + "\n")
                    cache_f.flush()
        finally:
            cache_f.close()

    return _metrics(preds, labels)


def run_one(client: OpenAI, model: str, run: dict,
            item_meta: dict[int, str],
            max_rows: int | None, workers: int,
            cache_dir: Path,
            mode: str,
            n_runs: int,
            temperature: float) -> dict:
    """Run a single (test CSV, reasoning mode) n_runs times; aggregate."""
    name = run["name"]
    n = run["group_size"]
    test_csv: Path = run["test_csv"]
    if not test_csv.exists():
        logger.warning("[%s] missing %s -- skipping", name, test_csv)
        return {}

    df = pd.read_csv(test_csv)
    if max_rows is not None:
        df = df.head(max_rows)

    item_cols = [f"item{i}" for i in range(1, n + 1)]
    rows_texts: list[list[str]] = []
    dropped = 0
    for row in df[item_cols].itertuples(index=False, name=None):
        texts = [item_meta.get(int(i)) for i in row]
        if any(t is None for t in texts):
            dropped += 1
            rows_texts.append([])
        else:
            rows_texts.append(texts)
    labels = df[LABEL_COL].to_numpy().astype(np.int64)
    logger.info("[%s | mode=%s] N=%d rows=%d dropped(missing-metadata)=%d n_runs=%d temperature=%.2f",
                name, mode, n, len(df), dropped, n_runs, temperature)

    per_run_metrics: list[dict] = []
    for r in range(n_runs):
        cache_file = cache_dir / mode / f"run_{r}" / f"{name}.jsonl"
        m = score_one_pass(
            client, model, run, rows_texts, labels,
            workers=workers, cache_file=cache_file,
            mode=mode,
            temperature=temperature,
            seed=BASE_SEED + r,
        )
        logger.info("[%s | mode=%s | run %d/%d] acc=%.4f P=%.4f R=%.4f F1=%.4f AUC=%.4f",
                    name, mode, r + 1, n_runs,
                    m["test_accuracy"], m["test_precision"],
                    m["test_recall"], m["test_f1"], m["test_roc_auc"])
        per_run_metrics.append(m)

    metrics = aggregate(per_run_metrics)
    metrics.update({
        "name": name,
        "mode": mode,
        "group_size": n,
        "test_csv": str(test_csv),
        "test_n": int(len(df)),
        "dropped": int(dropped),
        "model": model,
        "n_runs": int(n_runs),
        "temperature": float(temperature),
    })
    logger.info("[%s | mode=%s] mean F1=%.4f \u00b1 %.4f over %d runs",
                name, mode, metrics["test_f1"], metrics["test_f1_std"], n_runs)
    return metrics


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="Model id, e.g. google/gemma-4-26b-a4b-it (OpenRouter) "
                         "or the HF / engine name your local server uses.")
    ap.add_argument("--base-url", default=OPENROUTER_BASE_URL,
                    help=f"OpenAI-compatible base URL. Default: {OPENROUTER_BASE_URL}. "
                         "Use http://localhost:8000/v1 (or wherever) for self-hosted.")
    ap.add_argument("--api-key-env", default=None,
                    help="Env var to read the API key from. Auto-picks OPENROUTER_API_KEY when "
                         "talking to OpenRouter, otherwise defaults to 'EMPTY' so vLLM/TRT-LLM work.")
    ap.add_argument("--runs", nargs="*", default=None,
                    help="Subset of run names to execute (default: all 8).")
    ap.add_argument("--modes", nargs="+", default=["low"], choices=REASONING_MODES,
                    help="One or more reasoning modes to run. "
                         "Each mode is a complete pass over the data. "
                         "Default: low. Pass 'none low' to ablate thinking on/off.")
    ap.add_argument("--workers", type=int, default=None,
                    help="Parallel in-flight requests. Default 8 vs OpenRouter, "
                         "64 vs a local server (TRT-LLM / vLLM batch internally).")
    ap.add_argument("--n-runs", type=int, default=1,
                    help="LLM passes per (mode, test file). Metrics reported as "
                         "mean +/- std across runs. Set to 10 to match other baselines.")
    ap.add_argument("--temperature", type=float, default=None,
                    help="Sampling temperature. Default: 0.0 when --n-runs=1, "
                         f"{DEFAULT_MULTIRUN_TEMPERATURE} when --n-runs>1.")
    ap.add_argument("--max-rows", type=int, default=None,
                    help="Cap rows per CSV (smoke testing).")
    ap.add_argument("--output", default=None,
                    help="Metrics CSV path. Default: results/llm_<model>.csv.")
    ap.add_argument("--cache-dir", default=None,
                    help="Per-row prediction cache dir. Default: results/cache/<model>/.")
    args = ap.parse_args()

    is_openrouter = OPENROUTER_BASE_URL in args.base_url
    if args.api_key_env:
        api_key_env = args.api_key_env
    elif is_openrouter:
        api_key_env = "OPENROUTER_API_KEY"
    else:
        api_key_env = None  # local server: no key needed
    api_key = os.environ.get(api_key_env) if api_key_env else "EMPTY"
    if is_openrouter and not api_key:
        print("ERROR: set OPENROUTER_API_KEY", file=sys.stderr)
        return 2
    api_key = api_key or "EMPTY"

    if args.workers is None:
        args.workers = 8 if is_openrouter else 64
    n_runs = max(1, int(args.n_runs))
    if args.temperature is not None:
        temperature = float(args.temperature)
    else:
        temperature = 0.0 if n_runs == 1 else DEFAULT_MULTIRUN_TEMPERATURE
    if n_runs > 1 and temperature == 0.0:
        logger.warning("--n-runs=%d with temperature=0.0 -- runs may be (nearly) identical "
                       "and std will under-estimate true variance", n_runs)

    modes = list(dict.fromkeys(args.modes))  # de-dup while preserving order

    logger.info("base_url=%s model=%s modes=%s n_runs=%d temperature=%.2f workers=%d",
                args.base_url, args.model, modes, n_runs, temperature, args.workers)

    model_slug = args.model.replace("/", "__")
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    out_csv   = Path(args.output)    if args.output    else results_dir / f"llm_{model_slug}.csv"
    cache_dir = Path(args.cache_dir) if args.cache_dir else results_dir / "cache" / model_slug

    client_kwargs: dict = {"api_key": api_key, "base_url": args.base_url}
    if is_openrouter:
        client_kwargs["default_headers"] = {
            "HTTP-Referer": ..., # TODO
            "X-Title": "LLM baseline",
        }
    client = OpenAI(**client_kwargs)

    item_meta = build_item_metadata()
    logger.info("loaded metadata for %d test items from %s", len(item_meta), ITEMS_TEST_CSV)

    runs = RUNS if not args.runs else [r for r in RUNS if r["name"] in set(args.runs)]
    if args.runs and len(runs) != len(args.runs):
        missing = set(args.runs) - {r["name"] for r in runs}
        logger.warning("unknown run names ignored: %s", missing)

    all_metrics: list[dict] = []
    try:
        for mode in modes:
            for run in runs:
                m = run_one(client, args.model, run, item_meta,
                            max_rows=args.max_rows, workers=args.workers,
                            cache_dir=cache_dir,
                            mode=mode,
                            n_runs=n_runs, temperature=temperature)
                if m:
                    all_metrics.append(m)
    except FatalLLMError:
        logger.error("aborting after fatal LLM error; partial progress cached in %s. "
                     "Re-run the same command after fixing credentials/credits.", cache_dir)
        return 3

    if not all_metrics:
        logger.error("no runs produced metrics")
        return 1

    df_out = pd.DataFrame(all_metrics).set_index(["name", "mode"])
    df_out.to_csv(out_csv)
    print(df_out.to_string())
    print(f"\nWrote metrics -> {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
