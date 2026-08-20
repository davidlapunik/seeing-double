import os
from pathlib import Path
import logging
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def find_project_root(marker_files=('.git', 'pyproject.toml', 'setup.py', 'requirements.txt')):
    current = Path.cwd()
    for parent in [current] + list(current.parents):
        if any((parent / marker).exists() for marker in marker_files):
            return str(parent)
    raise FileNotFoundError("Could not find project root")


ROOT_FOLDER = find_project_root()
os.chdir(ROOT_FOLDER)

logging.basicConfig(
    format="%(asctime)s : %(levelname)s : %(name)s : %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")
RESULTS_DIR = Path("results") / TIMESTAMP
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LABEL_COL    = "label"
N_THRESHOLDS = 500
N_REPEATS    = 10      # repeat each run with different seeds; metrics are reported as mean ± std
BASE_SEED    = 42      # base RNG seed; per-run / per-repeat seeds are derived from it
N_JOBS       = -1      # joblib parallelism: -1 -> all cores, 1 -> sequential
JOBLIB_BACKEND = "loky"  # "loky" (process-based, safest) or "threading"

GROUP_SIZES = list(range(5, 11))
TRAIN_GROUPS_CSV_TPL = "data/train_groups_{n}.csv"
TEST_GROUPS_CSV_TPL  = "data/groups_{n}.csv"

# Default size-based runs: pair train_groups_{n}.csv with groups_{n}.csv for N=5..10.
RUNS = [
    {
        "name": f"size_{n}",
        "group_size": n,
        "train_csv": Path(TRAIN_GROUPS_CSV_TPL.format(n=n)),
        "test_csv":  Path(TEST_GROUPS_CSV_TPL.format(n=n)),
    }
    for n in GROUP_SIZES
]

# Custom-named runs (e.g. groups_hard_5.csv, groups_category_5.csv). Edit/add freely.
RUNS += [
    {
        "name": "hard_5",
        "group_size": 5,
        "train_csv": Path("data/train_groups_5.csv"),
        "test_csv":  Path("data/groups_hard_5.csv"),
    },
    {
        "name": "category_5",
        "group_size": 5,
        "train_csv": Path("data/train_groups_5.csv"),
        "test_csv":  Path("data/groups_category_5.csv"),
    },
]

def sweep_threshold(scores: np.ndarray, labels: np.ndarray, n: int = 500):
    """
    Sweep `n` threshold candidates between scores.min() and scores.max() and return the one
    that maximises F1 on (scores, labels).
    @param scores: np.ndarray (M,)
    @param labels: np.ndarray (M,) binary labels
    @param n: number of thresholds to sweep
    @return: (best_threshold, best_f1, thresholds, f1s)
    """
    thresholds = np.linspace(scores.min(), scores.max(), n)
    f1s = np.array([f1_score(labels, scores >= t, zero_division=0) for t in thresholds])
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx]), float(f1s[best_idx]), thresholds, f1s


def _seed_for(name: str, repeat: int) -> int:
    """Deterministic per-run / per-repeat seed derived from BASE_SEED + run name + repeat idx."""
    return (BASE_SEED + repeat * 1_000_003 + hash(name)) & 0xFFFFFFFF


def evaluate_run_random(name: str, group_size: int, train_csv: Path, test_csv: Path,
                        n_repeats: int = N_REPEATS, n_thresholds: int = N_THRESHOLDS) -> dict:
    """
    Random baseline: ignore item ids, assign U[0, 1) to every row, sweep threshold on train F1,
    evaluate on test. Repeats are averaged (mean) per metric; sample arrays are kept for the
    last repeat only (used for diagnostics).
    @param name: short identifier for the run
    @param group_size: number of itemX columns (informational only)
    @param train_csv: Path to train groups CSV
    @param test_csv: Path to test groups CSV
    @param n_repeats: number of random seeds to average over
    @param n_thresholds: number of threshold candidates for the sweep
    @return: dict with metrics + arrays for the last repeat (for diagnostics)
    """
    train_df = pd.read_csv(train_csv)
    test_df  = pd.read_csv(test_csv)
    train_labels = train_df[LABEL_COL].to_numpy().astype(np.int64)
    test_labels  = test_df[LABEL_COL].to_numpy().astype(np.int64)

    per_repeat_metrics: List[Dict[str, float]] = []
    last_train_scores = None
    last_test_scores  = None
    last_thresholds   = None
    last_train_f1s    = None
    last_threshold    = float("nan")

    for repeat in range(n_repeats):
        rng = np.random.default_rng(_seed_for(name, repeat))
        train_scores = rng.random(len(train_df), dtype=np.float32)
        test_scores  = rng.random(len(test_df),  dtype=np.float32)

        best_threshold, best_train_f1, thresholds, train_f1s = sweep_threshold(
            train_scores, train_labels, n=n_thresholds
        )
        test_pred = (test_scores >= best_threshold).astype(np.int64)
        out_file = RESULTS_DIR / f"predictions_random_{name}_{repeat}.csv"
        pd.DataFrame({"label": test_labels, "prediction": test_pred}).to_csv(out_file, index=False)
        logger.info("Saved predictions to %s", out_file)
        precision, recall, f1, _ = precision_recall_fscore_support(
            test_labels, test_pred, average="binary", zero_division=0
        )
        accuracy = accuracy_score(test_labels, test_pred)
        try:
            auc = roc_auc_score(test_labels, test_scores)
        except ValueError:
            auc = float("nan")

        per_repeat_metrics.append({
            "threshold": best_threshold,
            "train_f1": best_train_f1,
            "test_accuracy": float(accuracy),
            "test_precision": float(precision),
            "test_recall": float(recall),
            "test_f1": float(f1),
            "test_roc_auc": float(auc),
        })
        last_train_scores, last_test_scores = train_scores, test_scores
        last_thresholds, last_train_f1s, last_threshold = thresholds, train_f1s, best_threshold

    mean_metrics = {k: float(np.mean([m[k] for m in per_repeat_metrics])) for k in per_repeat_metrics[0]}
    std_metrics  = {f"{k}_std": float(np.std([m[k] for m in per_repeat_metrics])) for k in per_repeat_metrics[0]}

    return {
        "name": name,
        "group_size": group_size,
        "train_csv": str(train_csv),
        "test_csv": str(test_csv),
        "n_repeats": n_repeats,
        "test_n": int(len(test_labels)),
        **mean_metrics,
        **std_metrics,
        # diagnostic-only arrays (last repeat)
        "_train_scores": last_train_scores,
        "_train_labels": train_labels,
        "_test_scores":  last_test_scores,
        "_test_labels":  test_labels,
        "_thresholds":   last_thresholds,
        "_train_f1s":    last_train_f1s,
        "_last_threshold": last_threshold,
    }

# Defensive: dedupe run names.
_names = [r["name"] for r in RUNS]
if len(_names) != len(set(_names)):
    raise ValueError(f"Duplicate run names in RUNS: {_names}")

logger.info("Launching %d runs with N_JOBS=%d (backend=%s), N_REPEATS=%d",
            len(RUNS), N_JOBS, JOBLIB_BACKEND, N_REPEATS)

results_list = Parallel(n_jobs=N_JOBS, backend=JOBLIB_BACKEND, verbose=10)(
    delayed(evaluate_run_random)(
        name=run["name"],
        group_size=run["group_size"],
        train_csv=run["train_csv"],
        test_csv=run["test_csv"],
        n_repeats=N_REPEATS,
        n_thresholds=N_THRESHOLDS,
    )
    for run in RUNS
)
all_results = {r["name"]: r for r in results_list}
logger.info("Finished %d runs.", len(all_results))

# Numeric summary: each mean metric is shown alongside its std across N_REPEATS.
mean_metric_names = [
    "threshold", "train_f1",
    "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc",
]
id_cols = ["group_size", "train_csv", "test_csv", "n_repeats", "test_n"]
metric_cols = id_cols + sum([[m, f"{m}_std"] for m in mean_metric_names], [])
summary_df = pd.DataFrame([
    {"name": r["name"], **{k: r[k] for k in metric_cols}} for r in all_results.values()
]).set_index("name")
summary_df

# Pretty `mean ± std` table for each run (paper-ready).
def _fmt_mean_std(mean: float, std: float, decimals: int = 4) -> str:
    if np.isnan(mean):
        return "-"
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"

pretty_df = pd.DataFrame(
    {
        m: [_fmt_mean_std(r[m], r[f"{m}_std"]) for r in all_results.values()]
        for m in mean_metric_names
    },
    index=list(all_results.keys()),
)
pretty_df.index.name = "name"
pretty_df

import matplotlib.pyplot as plt

DIAG_RUN = "size_5"  # pick which run name (key in all_results) to plot per-run diagnostics for
r = all_results[DIAG_RUN]

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(r["_train_scores"][r["_train_labels"] == 0], bins=60, alpha=0.6, label="label=0")
ax[0].hist(r["_train_scores"][r["_train_labels"] == 1], bins=60, alpha=0.6, label="label=1")
ax[0].axvline(r["_last_threshold"], color="red", linestyle="--", label=f"thr={r['_last_threshold']:.3f}")
ax[0].set_title(f"Train random scores by label ({DIAG_RUN})")
ax[0].set_xlabel("random score")
ax[0].legend()

ax[1].plot(r["_thresholds"], r["_train_f1s"])
ax[1].axvline(r["_last_threshold"], color="red", linestyle="--")
ax[1].set_title(f"Train F1 vs threshold ({DIAG_RUN})")
ax[1].set_xlabel("threshold")
ax[1].set_ylabel("F1")
plt.tight_layout()
plt.savefig(f"plot_random_{DIAG_RUN}.png")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for name, r in all_results.items():
    precisions, recalls, _ = precision_recall_curve(r["_test_labels"], r["_test_scores"])
    fpr, tpr, _ = roc_curve(r["_test_labels"], r["_test_scores"])
    ax[0].plot(recalls, precisions, label=name)
    ax[1].plot(fpr, tpr, label=f"{name} AUC={r['test_roc_auc']:.3f}")

ax[0].set_title("Test precision-recall (random baseline)")
ax[0].set_xlabel("recall")
ax[0].set_ylabel("precision")
ax[0].legend()

ax[1].plot([0, 1], [0, 1], linestyle="--", color="grey")
ax[1].set_title("Test ROC (random baseline)")
ax[1].set_xlabel("FPR")
ax[1].set_ylabel("TPR")
ax[1].legend()
plt.tight_layout()
plt.savefig("plot_random_roc.png")

