"""
src/prepare.py

DVC stage: prepare
Loads raw CSVs, cleans text, splits train/test, saves as parquet.

Why parquet?
  - Typed columns (sentiment stays int, not string)
  - ~3× smaller than CSV for text data
  - The train stage reads directly without re-cleaning

Run:
    python src/prepare.py --dataset sentiment140
    python src/prepare.py --dataset amazon
    # or via DVC: dvc repro prepare
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf
from sklearn.model_selection import train_test_split

from data_loader import load_dataset
from preprocessing.text_preprocessor import TextPreprocessor

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main(dataset: str):
    # Load config from YAML files (same as Hydra reads, but manually here
    # because prepare.py is a standalone DVC stage, not a Hydra app)
    data_cfg     = OmegaConf.load("configs/data.yaml")
    prep_cfg     = OmegaConf.load("configs/preprocessing.yaml")
    split_cfg    = data_cfg.split

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"[prepare] Loading {dataset}...")
    df = load_dataset(dataset, data_cfg.data[dataset])

    log.info("[prepare] Cleaning text...")
    prep = TextPreprocessor.from_config(prep_cfg, dataset=dataset)
    df["text"] = df["text"].apply(prep.clean)

    log.info("[prepare] Splitting...")
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["sentiment"],
        test_size=split_cfg.test_size,
        random_state=split_cfg.random_state,
        stratify=df["sentiment"],
    )

    train_df = pd.DataFrame({"text": X_train, "sentiment": y_train})
    test_df  = pd.DataFrame({"text": X_test,  "sentiment": y_test})

    train_path = out_dir / f"{dataset}_train.parquet"
    test_path  = out_dir / f"{dataset}_test.parquet"

    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)

    log.info(f"[prepare] Saved {len(train_df):,} train rows → {train_path}")
    log.info(f"[prepare] Saved {len(test_df):,} test rows  → {test_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", 
                        choices=["sentiment140", "amazon"],
                        help="Which dataset to prepare (omitting processes both)")
    args = parser.parse_args()
    
    # If a specific dataset is passed, run only that one. 
    # Otherwise, process both sequentially.
    if args.dataset:
        main(args.dataset)
    else:
        log.info("No dataset specified. Preparing all datasets defined in pipeline...")
        main("sentiment140")
        main("amazon")
