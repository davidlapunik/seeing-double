import argparse
import glob
import logging
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

logging.basicConfig(
    format="%(asctime)s : %(levelname)s : %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# Where the ground-truth group CSVs live. Each test split jsonl carries only a row
# index `i` + `pred`, so the label is looked up from the matching groups_*.csv.
DEFAULT_DATA_DIR = Path("data")

LABEL_COL = "label"


def groups_csv_for_split(split: str, data_dir: Path) -> Path:
    """
    Map a split name (the jsonl stem) to its ground-truth groups CSV.
    size_5 -> groups_5.csv, hard_5 -> groups_hard_5.csv, category_5 -> groups_category_5.csv
    @param split: jsonl file stem, e.g. "size_5", "hard_5", "category_5"
    @param data_dir: directory holding the groups_*.csv files
    @return: Path to the matching groups CSV
    """
    if split.startswith("size_"):
        return data_dir / f"groups_{split[len('size_'):]}.csv"
    return data_dir / f"groups_{split}.csv"


# Cache labels per groups CSV so we read each one at most once across all runs.
_label_cache: dict[Path, np.ndarray] = {}


def load_labels(groups_csv: Path) -> np.ndarray:
    if groups_csv not in _label_cache:
        labels = pd.read_csv(groups_csv, usecols=[LABEL_COL])[LABEL_COL].to_numpy()
        _label_cache[groups_csv] = labels
    return _label_cache[groups_csv]


def load_split_jsonl(jsonl_path: Path, data_dir: Path) -> pd.DataFrame:
    """
    Read one split jsonl ({"i": <row idx>, "pred": 0|1}) and join each prediction to the
    label at row `i` of the corresponding groups CSV.
    @param jsonl_path: path to the split jsonl
    @param data_dir: directory holding the groups_*.csv files
    @return: DataFrame with columns [label, prediction]
    """
    split = jsonl_path.stem
    groups_csv = groups_csv_for_split(split, data_dir)
    if not groups_csv.exists():
        raise FileNotFoundError(
            f"Ground-truth file {groups_csv} not found for split '{split}' "
            f"(from {jsonl_path}). Pass --data-dir if your groups CSVs live elsewhere."
        )

    preds_df = pd.read_json(jsonl_path, lines=True)
    labels = load_labels(groups_csv)

    idx = preds_df["i"].to_numpy()
    if idx.min() < 0 or idx.max() >= len(labels):
        raise IndexError(
            f"{jsonl_path}: index range [{idx.min()}, {idx.max()}] is out of bounds "
            f"for {groups_csv} with {len(labels)} rows."
        )

    return pd.DataFrame({
        "label": labels[idx],
        "prediction": preds_df["pred"].to_numpy(),
    })


def _run_number(run_dir: Path) -> int:
    """Extract the integer N from a 'run_N' directory name (for sorting / labelling)."""
    m = re.search(r"(\d+)$", run_dir.name)
    return int(m.group(1)) if m else -1


def evaluate_run_dir(run_dir: Path, data_dir: Path, out_dir: Path) -> float | None:
    """
    Concatenate every split jsonl in `run_dir` into a single (label, prediction) frame,
    save it, and return the global F1 across all splits for this run.
    """
    jsonl_files = sorted(glob.glob(str(run_dir / "*.jsonl")))
    if not jsonl_files:
        logger.warning(f"No .jsonl files found in {run_dir}")
        return None

    dfs = []
    for jf in jsonl_files:
        try:
            dfs.append(load_split_jsonl(Path(jf), data_dir))
        except Exception as e:
            logger.error(f"Error processing {jf}: {e}")

    if not dfs:
        return None

    concat_df = pd.concat(dfs, ignore_index=True)

    n = _run_number(run_dir)
    concat_filename = out_dir / f"concat_predictions_{n}.csv"
    concat_df.to_csv(concat_filename, index=False)
    logger.debug(f"Saved concatenated file to {concat_filename}")

    f1 = f1_score(concat_df["label"], concat_df["prediction"], zero_division=0)
    logger.info(
        f"{run_dir.name} - F1 Score: {f1:.4f} "
        f"(from {len(jsonl_files)} files, {len(concat_df)} total rows)"
    )
    return f1


def evaluate_directory(results_dir: Path, data_dir: Path):
    if not results_dir.exists():
        logger.error(f"Directory {results_dir} does not exist.")
        return

    # The run_* dirs may sit directly under results_dir or one level down
    # (e.g. results/gemma4_low/low/run_0). Find them wherever they are.
    run_dirs = sorted(
        {Path(p).parent for p in glob.glob(str(results_dir / "**" / "*.jsonl"), recursive=True)},
        key=_run_number,
    )
    if not run_dirs:
        logger.warning(f"No run directories with .jsonl files found under {results_dir}")
        return

    logger.info(f"Evaluating directory: {results_dir} ({len(run_dirs)} runs)")

    f1_scores = []
    for run_dir in run_dirs:
        f1 = evaluate_run_dir(run_dir, data_dir, out_dir=results_dir)
        if f1 is not None:
            f1_scores.append(f1)

    if f1_scores:
        mean_f1 = np.mean(f1_scores)
        std_f1 = np.std(f1_scores)
        logger.info(f"=== Final Global F1 for {results_dir.name} ===")
        logger.info(f"Mean F1: {mean_f1:.4f} ± {std_f1:.4f} (over {len(f1_scores)} runs)")
    else:
        logger.warning(f"No valid data found to evaluate in {results_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Concatenate jsonl predictions ({'i', 'pred'} per row) and calculate global F1"
    )
    parser.add_argument("directories", nargs="+", type=Path, help="Paths to results directories")
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR,
        help="Directory containing the ground-truth groups_*.csv files (default: data)",
    )
    args = parser.parse_args()

    for d in args.directories:
        evaluate_directory(d, args.data_dir)


if __name__ == "__main__":
    main()
