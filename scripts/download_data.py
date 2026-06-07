"""
scripts/download_data.py

Downloads both datasets from Kaggle into data/raw/.
Run once before dvc repro.

Usage:
    # Set your Kaggle credentials first (one-time):
    #   export KAGGLE_USERNAME=your_username
    #   export KAGGLE_KEY=your_api_key
    # Or place ~/.kaggle/kaggle.json

    python scripts/download_data.py
    python scripts/download_data.py --dataset sentiment140   # only one
"""

import argparse
import logging
import os
import shutil
from pathlib import Path

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

RAW_DIR = Path("data/raw")

DATASETS = {
    "sentiment140": {
        "kaggle_id":    "kazanova/sentiment140",
        "raw_filename": "training.1600000.processed.noemoticon.csv",
        "target":       RAW_DIR / "sentiment140.csv",
    },
    "amazon": {
        "kaggle_id":    "snap/amazon-fine-food-reviews",
        "raw_filename": "Reviews.csv",
        "target":       RAW_DIR / "amazon.csv",
    },
}


def download(dataset_key: str) -> None:
    cfg = DATASETS[dataset_key]

    if cfg["target"].exists():
        log.info(f"[skip] {cfg['target']} already exists.")
        return

    try:
        import kagglehub
    except ImportError:
        raise ImportError("Run: pip install kagglehub")

    log.info(f"Downloading {dataset_key} from Kaggle ({cfg['kaggle_id']})...")
    source_path = kagglehub.dataset_download(cfg["kaggle_id"])

    # Walk downloaded folder to find the target file
    for root, _, files in os.walk(source_path):
        if cfg["raw_filename"] in files:
            src = Path(root) / cfg["raw_filename"]
            RAW_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, cfg["target"])
            log.info(f"Saved → {cfg['target']}")
            return

    raise FileNotFoundError(
        f"Expected file '{cfg['raw_filename']}' not found in Kaggle download.\n"
        f"Downloaded to: {source_path}"
    )


def main(datasets: list[str]) -> None:
    for ds in datasets:
        download(ds)
    log.info("All done. Run: dvc add data/raw/sentiment140.csv data/raw/amazon.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=list(DATASETS.keys()),
        help="Download only one dataset (default: both)",
    )
    args = parser.parse_args()
    targets = [args.dataset] if args.dataset else list(DATASETS.keys())
    main(targets)
