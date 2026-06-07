"""
src/data_loader.py

Loads datasets from local paths (already downloaded via scripts/download_data.py).
DVC tracks the raw files — this module just reads them.
"""

import logging
import pandas as pd
from pathlib import Path

logger = logging.getLogger(__name__)


def load_sentiment140(path: str, sample_frac: float = 1.0, random_state: int = 42) -> pd.DataFrame:
    """
    Loads Sentiment140 from local CSV.

    Label mapping: raw file uses 0 (negative) and 4 (positive).
    We remap 4 → 1 so all downstream code uses binary {0, 1}.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Sentiment140 not found at {path}.\n"
            "Run: python scripts/download_data.py"
        )

    cols = ["sentiment", "id", "date", "query", "user", "text"]
    df = pd.read_csv(path, header=None, names=cols, encoding="ISO-8859-1")
    df["sentiment"] = df["sentiment"].replace(4, 1)
    df = df[["text", "sentiment"]].dropna()

    if sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=random_state).reset_index(drop=True)
        logger.info(f"Sentiment140 sampled to {len(df):,} rows ({sample_frac:.0%})")
    else:
        logger.info(f"Sentiment140 loaded: {len(df):,} rows")

    return df


def load_amazon(path: str, sample_frac: float = 1.0, random_state: int = 42) -> pd.DataFrame:
    """
    Loads Amazon Fine Food Reviews from local CSV.

    Neutral reviews (Score=3) are dropped — they add noise to binary sentiment.
    Score >= 4  → positive (1)
    Score <= 2  → negative (0)

    Key difference vs Sentiment140:
    - Much longer average text (multi-sentence reviews vs tweets)
    - Cleaner language but contains HTML entities (<br />, &amp;)
    - Heavily class-imbalanced: ~78% positive
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Amazon reviews not found at {path}.\n"
            "Run: python scripts/download_data.py"
        )

    df = pd.read_csv(path)

    # Drop neutral reviews — Score 3 is ambiguous for binary sentiment
    df = df[df["Score"] != 3].copy()
    df["sentiment"] = (df["Score"] >= 4).astype(int)
    df = df[["Text", "sentiment"]].rename(columns={"Text": "text"}).dropna()

    if sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=random_state).reset_index(drop=True)
        logger.info(f"Amazon sampled to {len(df):,} rows ({sample_frac:.0%})")
    else:
        logger.info(f"Amazon loaded: {len(df):,} rows")

    class_dist = df["sentiment"].value_counts(normalize=True)
    logger.info(f"Class distribution — positive: {class_dist.get(1, 0):.1%}, negative: {class_dist.get(0, 0):.1%}")

    return df


def load_dataset(name: str, cfg) -> pd.DataFrame:
    """
    Dispatcher used by all pipeline stages.
    cfg is the Hydra DictConfig for the chosen dataset.
    """
    loaders = {
        "sentiment140": load_sentiment140,
        "amazon": load_amazon,
    }
    if name not in loaders:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {list(loaders)}")

    return loaders[name](
        path=cfg.path,
        sample_frac=cfg.get("sample_frac", 1.0),
        random_state=cfg.get("random_state", 42),
    )
