"""
src/evaluate.py

DVC stage: evaluate
Loads saved model artifacts and writes metrics.json for dvc metrics show / dvc plots.

Run:
    python src/evaluate.py --dataset sentiment140 --vectorizer tfidf
    dvc repro evaluate
    dvc metrics show
"""

import argparse
import json
import logging
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main(dataset: str, vectorizer: str):
    model_path = Path(f"models/{dataset}_{vectorizer}_model.pkl")
    vec_path   = Path(f"models/{dataset}_{vectorizer}_vectorizer.pkl")
    test_path  = Path(f"data/processed/{dataset}_test.parquet")

    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found. Run dvc repro train first.")
    if not test_path.exists():
        raise FileNotFoundError(f"{test_path} not found. Run dvc repro prepare first.")

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(vec_path, "rb") as f:
        vec = pickle.load(f)

    test_df = pd.read_parquet(test_path)
    X_test  = test_df["text"]
    y_test  = test_df["sentiment"]

    X_vec = vec.transform(X_test)
    preds = model.predict(X_vec)

    acc    = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)
    cm     = confusion_matrix(y_test, preds).tolist()

    # ── DVC metrics.json (dvc metrics show compares across commits) ───────────
    metrics = {
        "dataset":       dataset,
        "vectorizer":    vectorizer,
        "accuracy":      round(acc, 4),
        "f1_macro":      round(report["macro avg"]["f1-score"], 4),
        "f1_weighted":   round(report["weighted avg"]["f1-score"], 4),
        "precision_pos": round(report["1"]["precision"], 4),
        "recall_pos":    round(report["1"]["recall"], 4),
        "precision_neg": round(report["0"]["precision"], 4),
        "recall_neg":    round(report["0"]["recall"], 4),
    }

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    with open(reports_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ── DVC plots: confusion matrix in the format dvc plots expects ───────────
    cm_plot = [
        {"actual": "negative", "predicted": "negative", "count": cm[0][0]},
        {"actual": "negative", "predicted": "positive", "count": cm[0][1]},
        {"actual": "positive", "predicted": "negative", "count": cm[1][0]},
        {"actual": "positive", "predicted": "positive", "count": cm[1][1]},
    ]
    with open(reports_dir / "confusion_matrix.json", "w") as f:
        json.dump(cm_plot, f, indent=2)

    log.info(f"Accuracy:    {acc:.4f}")
    log.info(f"F1 (macro):  {report['macro avg']['f1-score']:.4f}")
    log.info(f"Metrics written → reports/metrics.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",    default="sentiment140",
                        choices=["sentiment140", "amazon"])
    parser.add_argument("--vectorizer", default="tfidf",
                        choices=["bow", "tfidf"])
    args = parser.parse_args()
    main(args.dataset, args.vectorizer)
