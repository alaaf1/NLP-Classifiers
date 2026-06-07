"""
src/build_index.py

DVC stage: build_index
Builds BM25 search index over both datasets and saves to models/.

Run:
    python src/build_index.py --dataset sentiment140
    python src/build_index.py --dataset amazon
    # or via DVC: dvc repro build_index
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from omegaconf import OmegaConf
from data_loader import load_dataset
from preprocessing.text_preprocessor import TextPreprocessor
from search.bm25_engine import BM25SearchEngine

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main(dataset: str):
    data_cfg = OmegaConf.load("configs/data.yaml")
    prep_cfg = OmegaConf.load("configs/preprocessing.yaml")
    out_dir  = Path("models")
    out_dir.mkdir(exist_ok=True)

    log.info(f"[build_index] Loading {dataset}...")
    df = load_dataset(dataset, data_cfg.data[dataset])

    # BM25 benefits from lemmatization (keeps real words, not stems)
    # but not stopword removal — IDF already downweights common words
    prep = TextPreprocessor.from_config(
        prep_cfg,
        dataset=dataset,
    )

    log.info("[build_index] Tokenizing corpus for BM25...")
    tokenized = [prep.tokenize(t) for t in df["text"].tolist()]
    sentiments = df["sentiment"].tolist()

    engine = BM25SearchEngine(k1=1.5, b=0.75)
    engine.build_index(df["text"].tolist(), tokenized, sentiments)

    index_path = out_dir / f"{dataset}_bm25_index.pkl"
    engine.save(str(index_path))
    log.info(f"[build_index] Index saved : {index_path}")

    # Quick sanity-check search
    query = "good product love it" if dataset == "amazon" else "great day happy"
    results = engine.search(query, top_k=3, preprocessor=prep)
    log.info(f"[build_index] Sanity check — top result for '{query}':")
    if results:
        log.info(f"  score={results[0].score:.3f}  text={results[0].text[:80]!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Change required to False so DVC can call it cleanly without arguments
    parser.add_argument("--dataset", required=False,
                        choices=["sentiment140", "amazon"])
    args = parser.parse_args()

    # If a dataset is provided in the command line, run only that one
    if args.dataset:
        main(args.dataset)
    # Otherwise, automatically process both to satisfy dvc.yaml requirements
    else:
        log.info("No dataset specified via CLI. Building indices for all datasets...")
        main("sentiment140")
        main("amazon")

