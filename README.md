# NLP LAB1 — Sentiment Classifier & Search Engine

End-to-end NLP system on Sentiment140 + Amazon Fine Food Reviews.
Data versioned with DVC · Experiments tracked with MLflow · Deployed via FastAPI + Docker.

---

## Project structure

```
nlp_lab1/
├── configs/
│   ├── data.yaml          ← dataset paths, split ratio
│   ├── preprocessing.yaml ← stopwords, stemming, lemmatization flags
│   └── train.yaml         ← model, vectorizer, MLflow URI
├── src/
│   ├── data_loader.py     ← loads sentiment140 / amazon from local CSV
│   ├── prepare.py         ← DVC stage: clean + split → parquet
│   ├── train.py           ← DVC stage: vectorize + train + MLflow log
│   ├── build_index.py     ← DVC stage: build BM25 search index
│   ├── evaluate.py        ← DVC stage: metrics.json for dvc metrics show
│   ├── vectorizers.py     ← BoW / TF-IDF factories
│   ├── preprocessing/
│   │   └── text_preprocessor.py
│   ├── search/
│   │   └── bm25_engine.py
│   └── embeddings/
│       └── embedding_models.py   ← Word2Vec, GloVe, Sentence Transformers
├── api/
│   └── app.py             ← FastAPI: /predict + /search
├── scripts/
│   └── download_data.py   ← one-time Kaggle download
├── params.yaml            ← single source of truth for dvc exp run
├── dvc.yaml               ← pipeline DAG
└── Dockerfile
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download data (one time)
```bash
# Set Kaggle credentials
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_api_key

python scripts/download_data.py
```

If data is already downloaded locally, just copy/symlink to `data/raw/`:
```
data/raw/sentiment140.csv
data/raw/amazon.csv
```

### 3. Initialize DVC + version the raw data
```bash
git init
dvc init

# Version raw data files (DVC stores them in .dvc/cache)
dvc add data/raw/sentiment140.csv data/raw/amazon.csv

git add data/raw/*.dvc .gitignore
git commit -m "chore: add raw data under DVC"
```

### 4. Connect DagsHub remote (replaces the MLflow tracking server from your MLOps lab)
```bash
# Replace <YOUR_USERNAME> and <YOUR_REPO> with your DagsHub details
dvc remote modify dagshub url https://dagshub.com/<YOUR_USERNAME>/nlp_lab1.dvc

export MLFLOW_TRACKING_URI=https://dagshub.com/<YOUR_USERNAME>/nlp_lab1.mlflow
export MLFLOW_TRACKING_USERNAME=<YOUR_USERNAME>
export MLFLOW_TRACKING_PASSWORD=<YOUR_DAGSHUB_TOKEN>
```

### 5. Run the full pipeline
```bash
dvc repro
```

This runs prepare → train → build_index → evaluate in dependency order.

### 6. Run experiment sweeps (DVC experiments)
```bash
# Swap vectorizer
dvc exp run --set-param train.vectorizer=bow

# Switch to Amazon dataset
dvc exp run --set-param train.dataset=amazon --set-param prepare.dataset=amazon

# Enable stemming
dvc exp run --set-param train.use_stemming=true

# Compare all runs
dvc exp show
```

### 7. Compare metrics across commits
```bash
dvc metrics show
dvc metrics diff HEAD~1   # vs last commit
```

---

## Hydra config overrides (train.py directly)
```bash
# Same Hydra override syntax as your MLOps labs
python src/train.py train.vectorizer=bow
python src/train.py train.dataset=amazon train.vectorizer=tfidf
python src/train.py train.use_stemming=true train.dataset=sentiment140
```

---

## API

### Start locally
```bash
export PYTHONPATH=src
uvicorn api.app:app --reload --port 8000
```

### Docker
```bash
docker build -t nlp-lab1 .
docker run -p 8000:8000 -v $(pwd)/models:/app/models nlp-lab1
```

### Endpoints

**Sentiment prediction**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This coffee tastes amazing!", "dataset": "amazon", "vectorizer": "tfidf"}'
```

**BM25 search with sentiment filter**
```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "great coffee rich aroma", "dataset": "amazon", "top_k": 5, "sentiment_filter": 1}'
```

**Health check**
```bash
curl http://localhost:8000/health
```

Interactive docs: http://localhost:8000/docs

---

## Key design decisions

| Decision | Sentiment140 | Amazon Reviews |
|---|---|---|
| HTML cleaning | Off (tweets have no HTML) | On (`<br />`, `&amp;`) |
| Contraction expansion | Critical (`don't` → `do not`) | Helpful |
| Negation preservation | On (tweets are short — negation matters) | On |
| `sublinear_tf` in TF-IDF | Less impact (tweets are short) | Important (long reviews) |
| Class balance | Balanced (800K each) | Imbalanced (~78% positive) |
| `stratify` in split | Optional | Required |
