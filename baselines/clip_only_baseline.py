import os
from pathlib import Path
import logging
import time

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


# Find ROOT_FOLDER by looking for a marker file
def find_project_root(marker_files=('.git', 'pyproject.toml', 'setup.py', 'requirements.txt')):
    current = Path.cwd()
    for parent in [current] + list(current.parents):
        if any((parent / marker).exists() for marker in marker_files):
            return str(parent)
    raise FileNotFoundError("Could not find project root")


ROOT_FOLDER = find_project_root()
print(ROOT_FOLDER)
os.chdir(ROOT_FOLDER)

import numpy as np

logging.basicConfig(
    format="%(asctime)s : %(levelname)s : %(name)s : %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")
RESULTS_DIR = Path("results") / TIMESTAMP
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_DIR = Path() / "data"

LABEL_COL    = "label"
N_THRESHOLDS = 500

# Repeated evaluation: scoring is deterministic, so we estimate variance via test-set
# bootstrap resampling. Repeat 0 is the original (non-resampled) test set; repeats >= 1
# are bootstrap samples whose dispersion gives the std of each metric.
N_REPEATS = 10
BASE_SEED = 42

train_df = pd.read_csv(DATASET_DIR / "train_split.csv")
val_df = pd.read_csv(DATASET_DIR / "val_split.csv")
test_df = pd.read_csv(DATASET_DIR / "test_split.csv")

# Item-level CLIP embedding splits.
# train_groups_*.csv must reference IDs from the train+val pool;
# groups_*.csv (test) must reference IDs from the test pool.
# The pools are guaranteed disjoint.
train_embeddings = np.load(DATASET_DIR / "embeddings_train.npy")
val_embeddings   = np.load(DATASET_DIR / "embeddings_val.npy")
test_embeddings  = np.load(DATASET_DIR / "embeddings_test.npy")
train_ids = np.load(DATASET_DIR / "item_ids_train.npy")
val_ids   = np.load(DATASET_DIR / "item_ids_val.npy")
test_ids  = np.load(DATASET_DIR / "item_ids_test.npy")
logger.info("train=%s val=%s test=%s", train_embeddings.shape, val_embeddings.shape, test_embeddings.shape)

# Broader train pool used by the train_groups_*.csv files (train + val).
train_groups_embeddings = np.concatenate([train_embeddings, val_embeddings], axis=0)
train_groups_ids        = np.concatenate([train_ids, val_ids], axis=0)
logger.info("group-train embeddings=%s", train_groups_embeddings.shape)

def l2_normalise(emb: np.ndarray) -> np.ndarray:
    """
    L2-normalise rows so that cosine similarity reduces to a dot product.
    @param emb: np.ndarray of shape (N, D)
    @return: np.ndarray of shape (N, D), float32, with unit-norm rows
    """
    emb = emb.astype(np.float32, copy=False)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return emb / norms


test_latent         = l2_normalise(test_embeddings)
train_groups_latent = l2_normalise(train_groups_embeddings)
logger.info(
    "normalised shapes: test=%s train_groups=%s",
    test_latent.shape, train_groups_latent.shape,
)

GROUP_SIZES = list(range(5, 11))
TRAIN_GROUPS_CSV_TPL = str(DATASET_DIR / "train_groups_{n}.csv")
TEST_GROUPS_CSV_TPL  = str(DATASET_DIR / "groups_{n}.csv")

RUNS = [
    {
        "name": f"size_{n}",
        "group_size": n,
        "train_csv": Path(TRAIN_GROUPS_CSV_TPL.format(n=n)),
        "test_csv":  Path(TEST_GROUPS_CSV_TPL.format(n=n)),
    }
    for n in GROUP_SIZES
]
RUNS += [
    {
        "name": "hard_5",
        "group_size": 5,
        "train_csv": DATASET_DIR / "train_groups_5.csv",
        "test_csv":  DATASET_DIR / "groups_hard_5.csv",
    },
    {
        "name": "category_5",
        "group_size": 5,
        "train_csv": DATASET_DIR / "train_groups_5.csv",
        "test_csv":  DATASET_DIR / "groups_category_5.csv",
    },
]

def score_groups(df: pd.DataFrame, id_to_row: dict, emb: np.ndarray, item_cols: list, chunk_size: int = 100_000):
    """
    For each row of `df`, compute the max pairwise cosine similarity over the items listed in
    `item_cols`, using the L2-normalised `emb` matrix. Rows with any id missing from `id_to_row`
    are dropped.
    @param df: DataFrame with columns item1..item{n_items} + label
    @param id_to_row: dict mapping item_id -> embedding row index
    @param emb: np.ndarray of L2-normalised embeddings, shape (N, D)
    @param item_cols: list of item column names to consider for the pairwise comparison
    @param chunk_size: number of rows processed per batch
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

    pair_idx = np.array(
        [(i, j) for i in range(n_items) for j in range(i + 1, n_items)], dtype=np.int64
    )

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

# Separate id->row lookups for each pool. train_groups_*.csv is indexed against
# the train+val pool, groups_*.csv (test) against the test pool.
train_groups_id_to_row = {int(item_id): i for i, item_id in enumerate(train_groups_ids)}
test_id_to_row         = {int(item_id): i for i, item_id in enumerate(test_ids)}


def _seed_for(name: str, repeat: int) -> int:
    """Deterministic per-run / per-repeat bootstrap seed."""
    return (BASE_SEED + repeat * 1_000_003 + hash(name)) & 0xFFFFFFFF


def evaluate_run(name: str, group_size: int, train_csv: Path, test_csv: Path,
                 n_repeats: int = N_REPEATS) -> dict:
    """
    Run the score / threshold-sweep / evaluate pipeline for a single (train_csv, test_csv) pair.
    Scoring is deterministic, so variance is estimated by bootstrap resampling the scored test
    rows. Repeat 0 is the original (non-resampled) test set; repeats >= 1 are bootstrap samples
    whose dispersion gives the std of each metric.
    @param name: short identifier for the run (used as result key + log prefix)
    @param group_size: integer N matching the number of itemX columns in the CSVs
    @param train_csv: Path to the train groups CSV (indexed against train_groups_ids pool)
    @param test_csv: Path to the test groups CSV (indexed against test_ids pool)
    @param n_repeats: number of bootstrap repeats (>=1). When 1, std == 0.
    @return: dict with mean/std metrics + arrays useful for diagnostics
    """
    item_cols = [f"item{i}" for i in range(1, group_size + 1)]
    train_groups_df_n = pd.read_csv(train_csv)
    test_groups_df_n  = pd.read_csv(test_csv)
    logger.info(
        "[%s | N=%d] train(%s)=%d positive=%d  test(%s)=%d positive=%d",
        name, group_size,
        train_csv.name, len(train_groups_df_n), int(train_groups_df_n[LABEL_COL].sum()),
        test_csv.name,  len(test_groups_df_n),  int(test_groups_df_n[LABEL_COL].sum()),
    )

    train_scores_n, train_labels_n, train_dropped_n = score_groups(
        train_groups_df_n, train_groups_id_to_row, train_groups_latent, item_cols=item_cols
    )
    test_scores_n, test_labels_n, test_dropped_n = score_groups(
        test_groups_df_n, test_id_to_row, test_latent, item_cols=item_cols
    )
    if len(train_scores_n) == 0:
        raise RuntimeError(
            f"[{name}] all {train_dropped_n} train rows dropped – item IDs in "
            f"{train_csv} don't match the train+val embedding pool. "
            f"Regenerate {train_csv.name} so it samples from train+val items."
        )
    logger.info(
        "[%s] train scored=%d dropped=%d  test scored=%d dropped=%d",
        name, len(train_scores_n), train_dropped_n,
        len(test_scores_n), test_dropped_n,
    )

    best_threshold_n, best_train_f1_n, thresholds_n, train_f1s_n = sweep_threshold(
        train_scores_n, train_labels_n, n=N_THRESHOLDS
    )

    M = len(test_scores_n)
    per_repeat: list = []
    for repeat in range(max(1, n_repeats)):
        if repeat == 0:
            sample_idx = np.arange(M)
        else:
            rng = np.random.default_rng(_seed_for(name, repeat))
            sample_idx = rng.integers(0, M, size=M)
        s = test_scores_n[sample_idx]
        y = test_labels_n[sample_idx]
        pred = (s >= best_threshold_n).astype(np.int64)
        out_file = RESULTS_DIR / f"predictions_clip_only_{name}_{repeat}.csv"
        pd.DataFrame({"label": y, "prediction": pred}).to_csv(out_file, index=False)
        logger.info("Saved predictions to %s", out_file)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y, pred, average="binary", zero_division=0
        )
        accuracy = accuracy_score(y, pred)
        try:
            auc = roc_auc_score(y, s)
        except ValueError:
            auc = float("nan")
        per_repeat.append({
            "test_accuracy": float(accuracy),
            "test_precision": float(precision),
            "test_recall": float(recall),
            "test_f1": float(f1),
            "test_roc_auc": float(auc),
        })
    metric_names = list(per_repeat[0].keys())
    mean_metrics = {k: float(np.mean([m[k] for m in per_repeat])) for k in metric_names}
    std_metrics  = {f"{k}_std": float(np.std([m[k] for m in per_repeat])) for k in metric_names}
    mean_metrics["threshold"] = best_threshold_n
    mean_metrics["train_f1"] = best_train_f1_n
    std_metrics["threshold_std"] = 0.0
    std_metrics["train_f1_std"] = 0.0

    logger.info(
        "[%s] best_threshold=%.4f  train_f1=%.4f  test_f1=%.4f ± %.4f  test_auc=%.4f ± %.4f",
        name, best_threshold_n, best_train_f1_n,
        mean_metrics["test_f1"],      std_metrics["test_f1_std"],
        mean_metrics["test_roc_auc"], std_metrics["test_roc_auc_std"],
    )

    return {
        "name": name,
        "group_size": group_size,
        "train_csv": str(train_csv),
        "test_csv": str(test_csv),
        "n_repeats": int(max(1, n_repeats)),
        "train_dropped": train_dropped_n,
        "test_dropped": test_dropped_n,
        "test_n": int(len(test_labels_n)),
        **mean_metrics,
        **std_metrics,
        # diagnostic-only arrays (original, non-bootstrapped)
        "_train_scores": train_scores_n,
        "_train_labels": train_labels_n,
        "_test_scores": test_scores_n,
        "_test_labels": test_labels_n,
        "_thresholds": thresholds_n,
        "_train_f1s": train_f1s_n,
    }


all_results = {}
for run in RUNS:
    key = run["name"]
    if key in all_results:
        raise ValueError(f"Duplicate run name: {key!r}")
    all_results[key] = evaluate_run(
        name=key,
        group_size=run["group_size"],
        train_csv=run["train_csv"],
        test_csv=run["test_csv"],
        n_repeats=N_REPEATS,
    )

# Numeric summary: each mean metric is paired with its bootstrap std.
mean_metric_names = [
    "threshold", "train_f1",
    "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc",
]
id_cols = ["group_size", "train_csv", "test_csv", "n_repeats", "test_n",
           "train_dropped", "test_dropped"]
metric_cols = id_cols + sum([[m, f"{m}_std"] for m in mean_metric_names], [])
summary_df = pd.DataFrame([
    {"name": r["name"], **{k: r[k] for k in metric_cols}} for r in all_results.values()
]).set_index("name")
summary_df

# Pretty `mean ± std` table for each run (paper-ready).
def _fmt_mean_std(mean: float, std: float, decimals: int = 4) -> str:
    if isinstance(mean, float) and np.isnan(mean):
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
ax[0].axvline(r["threshold"], color="red", linestyle="--", label=f"thr={r['threshold']:.3f}")
ax[0].set_title(f"Train max pairwise cosine (CLIP) by label ({DIAG_RUN})")
ax[0].set_xlabel("max pairwise cosine sim")
ax[0].legend()

ax[1].plot(r["_thresholds"], r["_train_f1s"])
ax[1].axvline(r["threshold"], color="red", linestyle="--")
ax[1].set_title(f"Train F1 vs threshold ({DIAG_RUN})")
ax[1].set_xlabel("threshold")
ax[1].set_ylabel("F1")
plt.tight_layout()
plt.savefig(f"plot_clip_only_{DIAG_RUN if 'DIAG_RUN' in locals() else 'eval'}.png")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for name, r in all_results.items():
    precisions, recalls, _ = precision_recall_curve(r["_test_labels"], r["_test_scores"])
    fpr, tpr, _ = roc_curve(r["_test_labels"], r["_test_scores"])
    ax[0].plot(recalls, precisions, label=name)
    ax[1].plot(fpr, tpr, label=f"{name} AUC={r['test_roc_auc']:.3f} ± {r['test_roc_auc_std']:.3f}")

ax[0].set_title("Test precision-recall")
ax[0].set_xlabel("recall")
ax[0].set_ylabel("precision")
ax[0].legend()

ax[1].plot([0, 1], [0, 1], linestyle="--", color="grey")
ax[1].set_title("Test ROC")
ax[1].set_xlabel("FPR")
ax[1].set_ylabel("TPR")
ax[1].legend()
plt.tight_layout()
plt.savefig("plot_clip_only_roc.png")

summary_df

