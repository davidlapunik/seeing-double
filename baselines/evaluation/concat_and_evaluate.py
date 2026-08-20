import argparse
import glob
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

logging.basicConfig(
    format="%(asctime)s : %(levelname)s : %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

def evaluate_directory(results_dir: Path):
    if not results_dir.exists():
        logger.error(f"Directory {results_dir} does not exist.")
        return

    logger.info(f"Evaluating directory: {results_dir}")
    f1_scores = []

    for repeat in range(10):
        # Find all files for this repeat
        # We assume the pattern is predictions_*_size_X_{repeat}.csv or predictions_*_category_5_{repeat}.csv
        # Let's just match *_{repeat}.csv
        pattern = str(results_dir / f"*_{repeat}.csv")
        files = glob.glob(pattern)
        
        if not files:
            logger.warning(f"No files found for repeat {repeat} in {results_dir}")
            continue
            
        dfs = []
        for file in files:
            try:
                df = pd.read_csv(file)
                dfs.append(df)
            except Exception as e:
                logger.error(f"Error reading {file}: {e}")
                
        if not dfs:
            continue
            
        # Concatenate all dataframes for this repeat
        concat_df = pd.concat(dfs, ignore_index=True)
        
        # Save the concatenated dataframe
        concat_filename = results_dir / f"concat_predictions_{repeat}.csv"
        concat_df.to_csv(concat_filename, index=False)
        logger.debug(f"Saved concatenated file to {concat_filename}")
        
        # Calculate F1
        y_true = concat_df['label']
        y_pred = concat_df['prediction']
        f1 = f1_score(y_true, y_pred, zero_division=0)
        f1_scores.append(f1)
        logger.info(f"Repeat {repeat} - F1 Score: {f1:.4f} (from {len(files)} files, {len(concat_df)} total rows)")

    if f1_scores:
        mean_f1 = np.mean(f1_scores)
        std_f1 = np.std(f1_scores)
        logger.info(f"=== Final Global F1 for {results_dir.name} ===")
        logger.info(f"Mean F1: {mean_f1:.4f} ± {std_f1:.4f}")
    else:
        logger.warning(f"No valid data found to evaluate in {results_dir}")

def main():
    parser = argparse.ArgumentParser(description="Concatenate predictions and calculate global F1")
    parser.add_argument("directories", nargs="+", type=Path, help="Paths to results directories")
    args = parser.parse_args()

    for d in args.directories:
        evaluate_directory(d)

if __name__ == "__main__":
    main()
