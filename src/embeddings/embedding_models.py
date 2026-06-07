"""
src/embeddings/embedding_models.py

Three embedding strategies compared in this lab:
  1. Word2Vec (trained from scratch on the corpus)
  2. GloVe    (pre-trained, loaded from file or torchtext)
  3. Sentence Transformers (contextual, whole-sentence embeddings)

Key difference vs BoW / TF-IDF:
  - BoW / TF-IDF: "king" and "queen" are completely different dimensions
  - Word2Vec / GloVe: vector("king") - vector("man") + vector("woman") ≈ vector("queen")
  - Sentence Transformers: the same word gets *different* vectors depending
    on context ("bank of a river" vs "bank account")

Colab note: Sentence Transformers downloads ~90MB model on first run.
            Set SENTENCE_TRANSFORMERS_HOME=/content/drive/MyDrive/nlp_lab1/models
            so it persists across sessions.
"""

import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
from gensim.models import Word2Vec, KeyedVectors

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Shared aggregation helper
# ─────────────────────────────────────────────────────────────────────────────

def average_word_vectors(
    tokenized_texts: list[list[str]],
    word_vectors,           # gensim KeyedVectors or dict-like
    vector_size: int,
) -> np.ndarray:
    """
    Aggregates word-level embeddings into document-level vectors by averaging.

    Why averaging works well:
        - Simple and surprisingly effective for sentiment (smooth signal)
        - Alternative: TF-IDF weighted averaging (each word weighted by its IDF)
          — implement this as an extension for the report

    Why averaging fails for some tasks:
        - "not good" → average of [not_vec, good_vec] loses the negation signal
        - That's why Sentence Transformers matter for nuanced tasks
    """
    matrix = []
    oov_count = 0

    for tokens in tokenized_texts:
        valid_vectors = []
        for word in tokens:
            try:
                valid_vectors.append(word_vectors[word])
            except KeyError:
                oov_count += 1

        if valid_vectors:
            matrix.append(np.mean(valid_vectors, axis=0))
        else:
            matrix.append(np.zeros(vector_size))

    total_words = sum(len(t) for t in tokenized_texts)
    oov_rate = oov_count / max(total_words, 1)
    if oov_rate > 0.3:
        logger.warning(
            f"OOV rate {oov_rate:.1%} is high. "
            "Consider training on domain corpus or lowering min_count."
        )

    return np.array(matrix, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
#  Word2Vec (trained from scratch)
# ─────────────────────────────────────────────────────────────────────────────

class Word2VecEmbedder:
    """
    Trains a Word2Vec model on your corpus and produces document vectors.

    Hyper-parameters that matter for this lab:
        vector_size: 100 works well for 1M tweets. 300 for Amazon (richer vocab).
        window: 5 captures short-range context. Increase for long Amazon reviews.
        min_count: 2 removes rare words. Increase to 5 for noisy tweet data.
        sg=0: CBOW (faster). sg=1: Skip-gram (better for rare words).
    """

    def __init__(
        self,
        vector_size: int = 100,
        window: int = 5,
        min_count: int = 2,
        workers: int = 4,
        sg: int = 0,
        epochs: int = 5,
    ):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.sg = sg
        self.epochs = epochs
        self.model: Optional[Word2Vec] = None

    def train(self, tokenized_texts: list[list[str]]) -> "Word2VecEmbedder":
        logger.info(f"Training Word2Vec on {len(tokenized_texts):,} documents...")
        self.model = Word2Vec(
            sentences=tokenized_texts,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            sg=self.sg,
            epochs=self.epochs,
        )
        vocab_size = len(self.model.wv)
        logger.info(f"Word2Vec trained. Vocabulary: {vocab_size:,} words.")
        return self

    def transform(self, tokenized_texts: list[list[str]]) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call .train() first.")
        return average_word_vectors(
            tokenized_texts, self.model.wv, self.vector_size
        )

    def get_params(self) -> dict:
        return {
            "w2v_vector_size": self.vector_size,
            "w2v_window": self.window,
            "w2v_min_count": self.min_count,
            "w2v_sg": self.sg,
            "w2v_epochs": self.epochs,
        }

    def save(self, path: str):
        self.model.save(path)

    @classmethod
    def load(cls, path: str) -> "Word2VecEmbedder":
        embedder = cls()
        embedder.model = Word2Vec.load(path)
        embedder.vector_size = embedder.model.vector_size
        return embedder


# ─────────────────────────────────────────────────────────────────────────────
#  GloVe (pre-trained)
# ─────────────────────────────────────────────────────────────────────────────

class GloVeEmbedder:
    """
    Loads pre-trained GloVe vectors and produces document-level embeddings.

    Why GloVe instead of / alongside Word2Vec?
        - GloVe was trained on 840B web tokens — it knows words your corpus
          may not have enough examples of (low frequency in tweets)
        - Particularly better for Amazon reviews where formal vocabulary matters
        - Trade-off: GloVe doesn't adapt to domain-specific slang in tweets

    How to get GloVe in Colab:
        !wget http://nlp.stanford.edu/data/glove.6B.zip -P /content/
        !unzip /content/glove.6B.zip -d /content/glove/
        # Then: GloVeEmbedder(glove_path="/content/glove/glove.6B.100d.txt")

        Or use torchtext (handled automatically if path is None):
        GloVeEmbedder()   # downloads glove.6B.100d automatically
    """

    def __init__(
        self,
        glove_path: Optional[str] = None,
        vector_size: int = 100,
        cache_dir: str = "/content/drive/MyDrive/nlp_lab1/models/glove",
    ):
        self.glove_path = glove_path
        self.vector_size = vector_size
        self.cache_dir = cache_dir
        self.word_vectors: Optional[dict] = None

    def load(self) -> "GloVeEmbedder":
        if self.glove_path and Path(self.glove_path).exists():
            self.word_vectors = self._load_from_file(self.glove_path)
        else:
            self.word_vectors = self._load_via_torchtext()
        logger.info(f"GloVe loaded: {len(self.word_vectors):,} vectors ({self.vector_size}d)")
        return self

    def transform(self, tokenized_texts: list[list[str]]) -> np.ndarray:
        if self.word_vectors is None:
            raise RuntimeError("Call .load() first.")
        return average_word_vectors(
            tokenized_texts, self.word_vectors, self.vector_size
        )

    def _load_from_file(self, path: str) -> dict:
        """Parse the raw GloVe text format: 'word f1 f2 ... f100'."""
        vectors = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip().split(" ")
                word = parts[0]
                try:
                    vectors[word] = np.array(parts[1:], dtype=np.float32)
                except ValueError:
                    continue
        return vectors

    def _load_via_torchtext(self) -> dict:
        """Download GloVe via torchtext — works in Colab without manual wget."""
        try:
            from torchtext.vocab import GloVe
            glove = GloVe(name="6B", dim=self.vector_size, cache=self.cache_dir)
            # Convert torchtext stoi/vectors to plain dict for unified interface
            vectors = {
                word: glove.vectors[idx].numpy()
                for word, idx in glove.stoi.items()
            }
            return vectors
        except Exception as e:
            logger.error(
                f"torchtext GloVe download failed: {e}\n"
                "Download manually:\n"
                "  !wget http://nlp.stanford.edu/data/glove.6B.zip\n"
                "  !unzip glove.6B.zip -d /content/glove/\n"
                "Then: GloVeEmbedder(glove_path='/content/glove/glove.6B.100d.txt')"
            )
            raise

    def get_params(self) -> dict:
        return {
            "glove_vector_size": self.vector_size,
            "glove_vocab_size": len(self.word_vectors) if self.word_vectors else 0,
        }


# ─────────────────────────────────────────────────────────────────────────────
#  Sentence Transformers (contextual, whole-sentence)
# ─────────────────────────────────────────────────────────────────────────────

class SentenceTransformerEmbedder:
    """
    Uses sentence-transformers to produce contextual sentence embeddings.

    Key conceptual difference from Word2Vec / GloVe:
        - Word2Vec: every occurrence of "great" gets the same vector
        - Sentence Transformers: "great food" vs "not great at all" → different
          sentence vectors because the full context is encoded

    This is why Sentence Transformers are state-of-the-art for semantic search
    but have a ~100× higher inference cost than BoW.

    Model choices for this lab:
        "all-MiniLM-L6-v2"    — 80MB, 384-dim, fast. Good default for tweets.
        "all-mpnet-base-v2"    — 420MB, 768-dim, best quality. Good for Amazon.
        "paraphrase-MiniLM-L3-v2" — 60MB, 384-dim. Fastest option for Colab.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 256,
        device: Optional[str] = None,
        cache_dir: Optional[str] = "/content/drive/MyDrive/nlp_lab1/models/sentence_transformers",
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.cache_dir = cache_dir
        self.model = None

    def load(self) -> "SentenceTransformerEmbedder":
        if self.cache_dir:
            os.environ["SENTENCE_TRANSFORMERS_HOME"] = self.cache_dir
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name, device=self.device)
            logger.info(f"Loaded Sentence Transformer: {self.model_name}")
        except ImportError:
            raise ImportError("Run: pip install sentence-transformers")
        return self

    def transform(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        """
        Encodes raw text strings (no pre-tokenization needed — the model
        handles its own tokenization with its own WordPiece/BPE vocabulary).
        """
        if self.model is None:
            raise RuntimeError("Call .load() first.")
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return embeddings

    @property
    def vector_size(self) -> int:
        if self.model is None:
            return 0
        return self.model.get_sentence_embedding_dimension()

    def get_params(self) -> dict:
        return {
            "st_model_name": self.model_name,
            "st_vector_size": self.vector_size,
            "st_batch_size": self.batch_size,
        }
