"""
api/app.py

FastAPI service exposing:
  POST /predict          — sentiment classification (both datasets)
  POST /search           — BM25 semantic search with sentiment filter
  GET  /health           — liveness probe for Docker
  GET  /model/info       — which model artifacts are loaded

Run locally:
    uvicorn api.app:app --reload --port 8000

Run via Docker:
    docker build -t nlp-lab1 .
    docker run -p 8000:8000 nlp-lab1
"""

import logging
import os
import pickle
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

app = FastAPI(
    title="NLP LAB1 — Sentiment & Search API",
    description="Sentiment classifier + BM25 search engine on Sentiment140 & Amazon Reviews",
    version="1.0.0",
)

# ── Artifact registry ─────────────────────────────────────────────────────────
# Loaded once on startup — not on every request.
_models: dict = {}
_vectorizers: dict = {}
_bm25_engines: dict = {}


@app.on_event("startup")
def load_artifacts():
    """
    Load all available models and indexes from models/ directory.
    Skips gracefully if a file is missing (not all combinations may be trained yet).
    """
    models_dir = Path(os.getenv("MODELS_DIR", "models"))

    combos = [
        ("sentiment140", "tfidf"),
        ("sentiment140", "bow"),
        ("amazon", "tfidf"),
        ("amazon", "bow"),
    ]
    for dataset, vectorizer in combos:
        key = f"{dataset}_{vectorizer}"
        model_path = models_dir / f"{key}_model.pkl"
        vec_path   = models_dir / f"{key}_vectorizer.pkl"
        if model_path.exists() and vec_path.exists():
            with open(model_path, "rb") as f:
                _models[key] = pickle.load(f)
            with open(vec_path, "rb") as f:
                _vectorizers[key] = pickle.load(f)
            log.info(f"Loaded classifier: {key}")

    for dataset in ["sentiment140", "amazon"]:
        index_path = models_dir / f"{dataset}_bm25_index.pkl"
        if index_path.exists():
            from src.search.bm25_engine import BM25SearchEngine
            _bm25_engines[dataset] = BM25SearchEngine.load(str(index_path))
            log.info(f"Loaded BM25 index: {dataset}")


# ── Request / Response schemas ────────────────────────────────────────────────

class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000,
                      example="This product is absolutely amazing!")
    dataset: str = Field("sentiment140", pattern="^(sentiment140|amazon)$")
    vectorizer: str = Field("tfidf", pattern="^(bow|tfidf)$")


class PredictResponse(BaseModel):
    text: str
    sentiment: int          # 0 = negative, 1 = positive
    label: str              # "positive" | "negative"
    confidence: float       # probability of predicted class
    model_key: str


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500,
                       example="great coffee taste rich aroma")
    dataset: str = Field("amazon", pattern="^(sentiment140|amazon)$")
    top_k: int = Field(10, ge=1, le=50)
    sentiment_filter: Optional[int] = Field(
        None, description="0=negative only, 1=positive only, null=all"
    )


class SearchHit(BaseModel):
    doc_id: int
    text: str
    score: float
    sentiment: int
    sentiment_label: str


class SearchResponse(BaseModel):
    query: str
    dataset: str
    total_hits: int
    sentiment_filter: Optional[int]
    results: list[SearchHit]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": list(_models.keys()),
        "indexes_loaded": list(_bm25_engines.keys()),
    }


@app.get("/model/info")
def model_info():
    return {
        "classifiers": list(_models.keys()),
        "bm25_indexes": list(_bm25_engines.keys()),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    key = f"{req.dataset}_{req.vectorizer}"

    if key not in _models:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{key}' not loaded. Train it first: dvc repro train"
        )

    model = _models[key]
    vec   = _vectorizers[key]

    X = vec.transform([req.text])
    pred  = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]

    return PredictResponse(
        text=req.text,
        sentiment=pred,
        label="positive" if pred == 1 else "negative",
        confidence=round(float(proba[pred]), 4),
        model_key=key,
    )


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    if req.dataset not in _bm25_engines:
        raise HTTPException(
            status_code=404,
            detail=f"BM25 index for '{req.dataset}' not loaded. Run: dvc repro build_index"
        )

    engine = _bm25_engines[req.dataset]
    results = engine.search(
        query=req.query,
        top_k=req.top_k,
        sentiment_filter=req.sentiment_filter,
    )

    hits = [
        SearchHit(
            doc_id=r.doc_id,
            text=r.text,
            score=round(r.score, 4),
            sentiment=r.sentiment,
            sentiment_label="positive" if r.sentiment == 1 else "negative",
        )
        for r in results
    ]

    return SearchResponse(
        query=req.query,
        dataset=req.dataset,
        total_hits=len(hits),
        sentiment_filter=req.sentiment_filter,
        results=hits,
    )
