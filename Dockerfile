FROM python:3.11-slim

WORKDIR /app

# Install system deps first (Docker layer caching — this rarely changes)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python deps before copying source
# (changes to src/ don't invalidate this layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK data at build time so the container is self-contained
RUN python -c "import nltk; \
    nltk.download('stopwords', quiet=True); \
    nltk.download('wordnet', quiet=True); \
    nltk.download('omw-1.4', quiet=True)"

# Copy source and model artifacts
COPY src/ ./src/
COPY api/ ./api/
COPY configs/ ./configs/

# Models are expected to be mounted or copied in at runtime.
# For production: COPY models/ ./models/
# For dev:        docker run -v $(pwd)/models:/app/models nlp-lab1

ENV PYTHONPATH=/app/src
ENV MODELS_DIR=/app/models

EXPOSE 8000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
