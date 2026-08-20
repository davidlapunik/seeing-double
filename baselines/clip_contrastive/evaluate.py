#!/usr/bin/env python3
"""Pre-trained projection-model baseline for the group-matching task.

1. Load item-level splits + raw input embeddings from disk.
2. Load a trained `SingleHiddenLayerModel` from disk and project the raw
   embeddings through it (L2-normalised latent vectors).
3. For each (train_groups, groups) CSV pair, score every N-tuple by the max
   pairwise cosine similarity of its projected embeddings, sweep a threshold on
   the train CSV (F1), and evaluate that threshold on the test CSV.
4. Write the raw per-row test predictions (score + label + threshold) for every
   run to <out-dir>/raw_predictions.csv, plus a per-run summary, plus 10
   bootstrap prediction dumps per run.

Example:
    python evaluate.py --model-dir model/ --data-dir data/
    python evaluate.py --model-dir model/ --group-sizes 5 6 7 --no-custom
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from model import SingleHiddenLayerModel

LABEL_COL = "label"
BASELINE_NAME = "pretrained_model"

logger = logging.getLogger("pretrained_model_baseline")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def project_embeddings(emb: np.ndarray, model: SingleHiddenLayerModel, batch_size: int) -> np.ndarray:
    """
    Project raw embeddings through the model in batches, L2-normalise the output,
    and return a contiguous float32 array on CPU.
    @param emb: np.ndarray of shape (N, input_dim).
    @param model: trained SingleHiddenLayerModel in eval mode.
    @param batch_size: rows per forward pass.
    @return: np.ndarray of shape (N, output_dim), L2-normalised.
    """
    tensor = torch.from_numpy(np.ascontiguousarray(emb)).float()
    chunks = []
    for start in range(0, tensor.shape[0], batch_size):
        batch = tensor[start:start + batch_size].to(DEVICE)
        out = model(batch)
        out = torch.nn.functional.normalize(out, p=2, dim=1)
        chunks.append(out.cpu())
    return torch.cat(chunks, dim=0).numpy().astype(np.float32)


def score_groups(df: pd.DataFrame, id_to_row: dict, emb: np.ndarray, item_cols: List[str],
                 chunk_size: int = 100_000):
    """
    For each row of `df`, compute the max pairwise cosine similarity over `item_cols`,
    using the L2-normalised `emb` matrix. Rows with any id missing are dropped.
    @param df: DataFrame with columns item1..item{n} + label.
    @param id_to_row: dict mapping item_id -> embedding row index.
    @param emb: np.ndarray of L2-normalised embeddings, shape (N, D).
    @param item_cols: list of item column names to compare pairwise.
    @param chunk_size: rows processed per batch.
    @return: (scores: np.ndarray (M,), labels: np.ndarray (M,), dropped: int)
    """
    n_items = len(item_cols)
    rows = np.full((len(df), n_items), -1, dtype=np.int64)
    for i, col in enumerate(item_cols):
        rows[:, i] = df[col].map(id_to_row).fillna(-1).astype(np.int64).to_numpy()
    keep_mask = (rows >= 0).all(axis=1)
    dropped = int((~keep_mask).sum())
    rows = rows[keep_mask]
    labels = df.loc[keep_mask, LABEL_COL].to_numpy().astype(np.int64)

    pair_idx = np.array([(i, j) for i in range(n_items) for j in range(i + 1, n_items)], dtype=np.int64)

    M = rows.shape[0]
    scores = np.empty(M, dtype=np.float32)
    for start in range(0, M, chunk_size):
        end = min(start + chunk_size, M)
        chunk_rows = rows[start:end]
        pair_sims = np.empty((pair_idx.shape[0], end - start), dtype=np.float32)
        for k, (i, j) in enumerate(pair_idx):
            pair_sims[k] = np.einsum("bd,bd->b", emb[chunk_rows[:, i]], emb[chunk_rows[:, j]])
        scores[start:end] = pair_sims.max(axis=0)
    return scores, labels, dropped


def sweep_threshold(scores: np.ndarray, labels: np.ndarray, n: int):
    """Sweep `n` thresholds in [min, max] and return (best_threshold, best_f1) by F1."""
    thresholds = np.linspace(scores.min(), scores.max(), n)
    f1s = np.array([f1_score(labels, scores >= t, zero_division=0) for t in thresholds])
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx]), float(f1s[best_idx])


def evaluate(scores: np.ndarray, labels: np.ndarray, threshold: float) -> Dict[str, float]:
    """Apply `threshold` and return accuracy / precision / recall / f1 / roc_auc."""
    pred = (scores >= threshold).astype(np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, pred, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(labels, scores)
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(auc),
        "n": int(len(labels)),
        "positive": int(labels.sum()),
    }


def build_runs(data_dir: Path, group_sizes: List[int], include_custom: bool) -> List[dict]:
    """
    Build the list of (name, group_size, train_csv, test_csv) runs: the size-based
    runs for each N, plus the custom hard_5 / category_5 runs.
    """
    runs = [
        {
            "name": f"size_{n}",
            "group_size": n,
            "train_csv": data_dir / f"train_groups_{n}.csv",
            "test_csv": data_dir / f"groups_{n}.csv",
        }
        for n in group_sizes
    ]
    if include_custom:
        runs += [
            {
                "name": "hard_5",
                "group_size": 5,
                "train_csv": data_dir / "train_groups_5.csv",
                "test_csv": data_dir / "groups_hard_5.csv",
            },
            {
                "name": "category_5",
                "group_size": 5,
                "train_csv": data_dir / "train_groups_5.csv",
                "test_csv": data_dir / "groups_category_5.csv",
            },
        ]
    return runs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="Directory holding the trained model (model.pt + config.json).")
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Directory holding the item-level splits + group CSVs.")
    parser.add_argument("--out-dir", type=Path, default=Path("results") / BASELINE_NAME,
                        help="Where raw_predictions.csv + summary.csv are written.")
    parser.add_argument("--group-sizes", type=int, nargs="+", default=list(range(5, 11)),
                        help="Group sizes N to evaluate (pairs train_groups_N.csv / groups_N.csv).")
    parser.add_argument("--no-custom", action="store_true",
                        help="Skip the custom hard_5 / category_5 runs.")
    parser.add_argument("--n-thresholds", type=int, default=100, help="Number of thresholds to sweep.")
    parser.add_argument("--batch-size", type=int, default=4096, help="Projection forward-pass batch size.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        format="%(asctime)s : %(levelname)s : %(name)s : %(message)s",
        level=logging.INFO,
        stream=sys.stdout,
    )
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    args.out_dir = args.out_dir / timestamp
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = args.data_dir

    # --- Load item-level splits + raw input embeddings --------------------------------
    train_embeddings = np.load(data_dir / "embeddings_train.npy")
    val_embeddings = np.load(data_dir / "embeddings_val.npy")
    test_embeddings = np.load(data_dir / "embeddings_test.npy")
    train_ids = np.load(data_dir / "item_ids_train.npy")
    val_ids = np.load(data_dir / "item_ids_val.npy")
    test_ids = np.load(data_dir / "item_ids_test.npy")
    logger.info("train=%s val=%s test=%s", train_embeddings.shape, val_embeddings.shape, test_embeddings.shape)

    # Broader train pool used by the group CSVs (train + val).
    train_groups_embeddings = np.concatenate([train_embeddings, val_embeddings], axis=0)
    train_groups_ids = np.concatenate([train_ids, val_ids], axis=0)

    # --- Load model + project embeddings ----------------------------------------------
    model = SingleHiddenLayerModel.from_disk(args.model_dir, DEVICE)
    logger.info("loaded model from %s on %s", args.model_dir, DEVICE)
    train_groups_latent = project_embeddings(train_groups_embeddings, model, args.batch_size)
    test_latent = project_embeddings(test_embeddings, model, args.batch_size)
    logger.info("projected: train_groups=%s test=%s", train_groups_latent.shape, test_latent.shape)

    train_groups_id_to_row = {int(item_id): i for i, item_id in enumerate(train_groups_ids)}
    test_id_to_row = {int(item_id): i for i, item_id in enumerate(test_ids)}

    # --- Score each run, collecting raw predictions + summary metrics -----------------
    runs = build_runs(data_dir, args.group_sizes, include_custom=not args.no_custom)
    raw_frames: List[pd.DataFrame] = []
    summary_rows: List[dict] = []

    for run in runs:
        name = run["name"]
        group_size = run["group_size"]
        item_cols = [f"item{i}" for i in range(1, group_size + 1)]
        train_groups_df = pd.read_csv(run["train_csv"])
        test_groups_df = pd.read_csv(run["test_csv"])
        logger.info(
            "[%s | N=%d] train(%s)=%d positive=%d  test(%s)=%d positive=%d",
            name, group_size,
            run["train_csv"].name, len(train_groups_df), int(train_groups_df[LABEL_COL].sum()),
            run["test_csv"].name, len(test_groups_df), int(test_groups_df[LABEL_COL].sum()),
        )

        train_scores, train_labels, train_dropped = score_groups(
            train_groups_df, train_groups_id_to_row, train_groups_latent, item_cols
        )
        test_scores, test_labels, test_dropped = score_groups(
            test_groups_df, test_id_to_row, test_latent, item_cols
        )
        logger.info(
            "[%s] train scored=%d dropped=%d  test scored=%d dropped=%d",
            name, len(train_scores), train_dropped, len(test_scores), test_dropped,
        )

        best_threshold, best_train_f1 = sweep_threshold(train_scores, train_labels, args.n_thresholds)
        test_metrics = evaluate(test_scores, test_labels, best_threshold)
        logger.info(
            "[%s] best_threshold=%.4f train_f1=%.4f test_f1=%.4f test_auc=%.4f",
            name, best_threshold, best_train_f1, test_metrics["f1"], test_metrics["roc_auc"],
        )

        # Generate 10 repetitions via bootstrapping.
        M = len(test_scores)
        for repeat in range(10):
            if repeat == 0:
                sample_idx = np.arange(M)
            else:
                rng = np.random.default_rng((42 + repeat * 1000003 + hash(name)) & 0xFFFFFFFF)
                sample_idx = rng.integers(0, M, size=M)

            s = test_scores[sample_idx]
            y = test_labels[sample_idx]
            pred = (s >= best_threshold).astype(np.int64)

            out_file = args.out_dir / f"predictions_pretrained_model_{name}_{repeat}.csv"
            pd.DataFrame({"label": y, "prediction": pred}).to_csv(out_file, index=False)
            logger.info("Saved predictions to %s", out_file)

        raw_frames.append(pd.DataFrame({
            "baseline": BASELINE_NAME,
            "run": name,
            "group_size": group_size,
            "test_csv": str(run["test_csv"]),
            "score": test_scores,
            "label": test_labels,
            "threshold": best_threshold,
            "prediction": (test_scores >= best_threshold).astype(np.int64),
        }))
        summary_rows.append({
            "name": name,
            "group_size": group_size,
            "train_csv": str(run["train_csv"]),
            "test_csv": str(run["test_csv"]),
            "train_dropped": train_dropped,
            "test_dropped": test_dropped,
            "threshold": best_threshold,
            "train_f1": best_train_f1,
            **{f"test_{k}": v for k, v in test_metrics.items()},
        })

    # --- Persist raw predictions + summary --------------------------------------------
    raw_predictions_df = pd.concat(raw_frames, ignore_index=True)
    raw_predictions_path = args.out_dir / "raw_predictions.csv"
    raw_predictions_df.to_csv(raw_predictions_path, index=False)
    logger.info("wrote %d raw predictions to %s", len(raw_predictions_df), raw_predictions_path)

    summary_df = pd.DataFrame(summary_rows).set_index("name")
    summary_path = args.out_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=True, float_format="%.6f")
    logger.info("wrote summary to %s", summary_path)
    print(summary_df.to_string())


if __name__ == "__main__":
    main()
