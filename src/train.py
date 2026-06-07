"""
src/train.py

DVC pipeline stage: train.
Replaces argparse with Hydra — config lives in configs/train.yaml.

Run directly:
    python src/train.py                          # uses configs/train.yaml defaults
    python src/train.py train.dataset=amazon     # override dataset
    python src/train.py train.vectorizer=bow train.use_stemming=true

Run via DVC:
    dvc repro train

MLflow experiments are logged to the URI set in configs/train.yaml
(point it at your DagsHub remote).
"""

import logging
import os
import pickle
from pathlib import Path

import hydra
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from omegaconf import DictConfig, OmegaConf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data_loader import load_dataset
from preprocessing.text_preprocessor import TextPreprocessor
from vectorizers import get_vectorizer

log = logging.getLogger(__name__)
 

@hydra.main(config_path="../configs", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    OmegaConf.set_struct(cfg, False)

    # ── 0. Setup ──────────────────────────────────────────────────────────────
    log.info(OmegaConf.to_yaml(cfg))

    out_dir = Path("models")
    out_dir.mkdir(exist_ok=True)

    # ── 1. MLflow setup ───────────────────────────────────────────────────────
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", cfg.mlflow.tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)

    # set_experiment() creates the experiment on the remote if it doesn't exist
    # and returns an Experiment object with the server-assigned ID.
    # We pass that ID explicitly to start_run() to avoid the DagsHub race
    # condition where the local SQLite cache holds a stale ID that the remote
    # REST store doesn't recognise → "RESOURCE_DOES_NOT_EXIST: Experiment ID not found"
    experiment = mlflow.set_experiment(cfg.mlflow.experiment_name)
    experiment_id = experiment.experiment_id

    run_name = f"{cfg.dataset}__{cfg.vectorizer}__stemming={cfg.use_stemming}"

    with mlflow.start_run(run_name=run_name, experiment_id=experiment_id):

        # Log full config as params (same pattern as your Hydra MLOps lab)
        mlflow.log_params({
            "dataset":     cfg.dataset,
            "vectorizer":  cfg.vectorizer,
            "use_stemming": cfg.use_stemming,
            "test_size":   cfg.split.test_size,
            "max_iter":    cfg.model.max_iter,
        })

        # ── 2. Load data ──────────────────────────────────────────────────────
        log.info(f"Loading {cfg.dataset}...")
        dataset_cfg = cfg.data[cfg.dataset]
        df = load_dataset(cfg.dataset, dataset_cfg)

        # ── 3. Preprocess ─────────────────────────────────────────────────────
        log.info("Preprocessing...")

        # use_stemming in train.yaml overrides preprocessing.yaml for this run
        prep_cfg = OmegaConf.merge(
            cfg.preprocessing,
            OmegaConf.create({"use_stemming": cfg.use_stemming,
                              "use_lemmatization": not cfg.use_stemming})
        )
        prep = TextPreprocessor.from_config(prep_cfg, dataset=cfg.dataset)
        mlflow.log_params(prep.as_params_dict())

        df["text"] = df["text"].astype(str)
        df["text"] = df["text"].apply(prep.clean)

        # ── 4. Split ──────────────────────────────────────────────────────────
        X_train, X_test, y_train, y_test = train_test_split(
            df["text"],
            df["sentiment"],
            test_size=cfg.split.test_size,
            random_state=cfg.split.random_state,
            stratify=df["sentiment"],           # important for imbalanced Amazon
        )
        log.info(f"Train: {len(X_train):,}  Test: {len(X_test):,}")
        mlflow.log_params({"train_size": len(X_train), "test_size_n": len(X_test)})

        # ── 5. Vectorize ──────────────────────────────────────────────────────
        log.info(f"Vectorizing with {cfg.vectorizer}...")
        vectorizer = get_vectorizer(cfg.vectorizer, cfg)
        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec  = vectorizer.transform(X_test)
        mlflow.log_params({
            "vocab_size":    len(vectorizer.vocabulary_),
            "max_features":  vectorizer.max_features,
        })

        # ── 6. Train ──────────────────────────────────────────────────────────
        log.info("Training LogisticRegression...")
        model = LogisticRegression(
            max_iter=cfg.model.max_iter,
            n_jobs=cfg.model.n_jobs,
            random_state=cfg.model.random_state,
        )
        model.fit(X_train_vec, y_train)

        # ── 7. Evaluate ───────────────────────────────────────────────────────
        preds = model.predict(X_test_vec)
        acc   = accuracy_score(y_test, preds)
        report = classification_report(y_test, preds, output_dict=True)

        log.info(f"\n{classification_report(y_test, preds)}")
        log.info(f"Accuracy: {acc:.4f}")

        # Log headline metrics — these show up in the MLflow comparison table
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_macro",    report["macro avg"]["f1-score"])
        mlflow.log_metric("f1_weighted", report["weighted avg"]["f1-score"])
        mlflow.log_metric("precision_macro", report["macro avg"]["precision"])
        mlflow.log_metric("recall_macro",    report["macro avg"]["recall"])

        # ── 8. Log model to MLflow ────────────────────────────────────────────
        # Wrap vectorizer + model in a Pipeline so a single artifact handles
        # raw-text input at inference time — no separate vectorizer pickle needed
        pipeline = Pipeline([
            ("vectorizer", vectorizer),
            ("classifier", model),
        ])
        signature = infer_signature(X_train[:5].tolist(), pipeline.predict(X_train[:5]))
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            signature=signature,
            input_example=X_train[:3].tolist(),
        )

        # ── 9. Save local artifacts for DVC to track ─────────────────────────
        model_path  = out_dir / f"{cfg.dataset}_{cfg.vectorizer}_model.pkl"
        vec_path    = out_dir / f"{cfg.dataset}_{cfg.vectorizer}_vectorizer.pkl"

        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        with open(vec_path, "wb") as f:
            pickle.dump(vectorizer, f)

        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(vec_path))

        log.info(f"Model saved : {model_path}")
        log.info(f"MLflow run: {mlflow.active_run().info.run_id}")


if __name__ == "__main__":
    main()
