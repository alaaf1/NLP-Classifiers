"""
src/search/bm25_engine.py

Production-grade BM25 search engine with sentiment-filtering support.
Runs over 500K+ Amazon / Sentiment140 documents.

BM25 (Best Match 25) improves on TF-IDF in two critical ways:
  1. Term frequency saturation: doubling a word's count doesn't double its score
  2. Document length normalization: a word in a short tweet vs a long review
     gets a fair comparison

Lab requirement: implement BM25 retrieval with sentiment filtering.
"""

import logging
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    doc_id: int
    text: str
    score: float
    sentiment: Optional[int] = None    # 0 = negative, 1 = positive, -1 = unknown
    metadata: Optional[dict] = None


class BM25SearchEngine:
    """
    BM25 search engine with optional sentiment filtering.

    Design decisions vs raw TF-IDF cosine search:
      - BM25 k1=1.5: controls TF saturation. Empirically better on short tweets.
      - BM25 b=0.75: length normalization. Tunable — lower b favors short docs.
      - Pre-tokenized corpus stored separately from raw text so retrieval
        doesn't re-tokenize on every query.

    Usage:
        engine = BM25SearchEngine()
        engine.build_index(texts, tokenized_texts, sentiments)
        results = engine.search("great coffee taste", top_k=10)
        results = engine.search("terrible service", top_k=10, sentiment_filter=0)
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.bm25: Optional[BM25Okapi] = None
        self.corpus_texts: list[str] = []
        self.corpus_tokens: list[list[str]] = []
        self.corpus_sentiments: list[int] = []
        self.is_built = False

    # ── Index building ───────────────────────────────────────────────────────

    def build_index(
        self,
        texts: list[str],
        tokenized_texts: list[list[str]],
        sentiments: Optional[list[int]] = None,
    ) -> None:
        """
        Build the BM25 index from a pre-tokenized corpus.

        Args:
            texts: Original raw (or lightly cleaned) text for display.
            tokenized_texts: Same documents, pre-tokenized into word lists.
                             Use get_bm25_preprocessor().tokenize() for each doc.
            sentiments: Optional list of 0/1 labels for filtering.
        """
        assert len(texts) == len(tokenized_texts), "texts and tokens must align"
        if sentiments:
            assert len(sentiments) == len(texts), "sentiments must align with texts"

        logger.info(f"Building BM25 index over {len(texts):,} documents...")
        t0 = time.time()

        self.corpus_texts = list(texts)
        self.corpus_tokens = list(tokenized_texts)
        self.corpus_sentiments = list(sentiments) if sentiments else [-1] * len(texts)

        # BM25Okapi is the standard Okapi BM25 variant — k1 and b are
        # passed in the constructor (rank-bm25 library default: k1=1.5, b=0.75)
        self.bm25 = BM25Okapi(self.corpus_tokens, k1=self.k1, b=self.b)
        self.is_built = True

        elapsed = time.time() - t0
        logger.info(f"Index built in {elapsed:.1f}s. Vocab size: {len(self.bm25.idf):,} terms")

    # ── Query ─────────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 10,
        sentiment_filter: Optional[int] = None,
        preprocessor=None,
    ) -> list[SearchResult]:
        """
        Search the index for documents relevant to the query.

        Args:
            query: Natural language query string.
            top_k: Number of results to return.
            sentiment_filter: 0 = negative only, 1 = positive only, None = all.
            preprocessor: TextPreprocessor instance for query tokenization.
                          If None, simple whitespace split is used.

        Returns:
            List of SearchResult objects, ranked by BM25 score descending.

        Why BM25 beats TF-IDF cosine for retrieval:
            TF-IDF cosine is biased toward long documents (more terms = more
            opportunities to match). BM25's length normalization (b parameter)
            corrects for this. On Amazon reviews, a 1000-word review and a
            50-word review are scored fairly against the same query.
        """
        if not self.is_built:
            raise RuntimeError("Call build_index() before searching.")

        # Tokenize query the same way as the corpus
        if preprocessor is not None:
            query_tokens = preprocessor.tokenize(query)
        else:
            query_tokens = query.lower().split()

        if not query_tokens:
            return []

        # BM25 scores all documents at once (returns numpy array)
        scores = self.bm25.get_scores(query_tokens)

        # Apply sentiment filter BEFORE ranking — we want top-k of the
        # filtered set, not filtered top-k (important difference!)
        if sentiment_filter is not None:
            mask = np.array([
                1 if s == sentiment_filter else 0
                for s in self.corpus_sentiments
            ])
            scores = scores * mask

        # Get top_k indices sorted by score descending
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] == 0:
                break  # All remaining scores are 0 (filtered out or no match)
            results.append(SearchResult(
                doc_id=int(idx),
                text=self.corpus_texts[idx],
                score=float(scores[idx]),
                sentiment=self.corpus_sentiments[idx],
                metadata={"bm25_rank": len(results) + 1},
            ))

        return results

    def search_with_explanation(self, query: str, top_k: int = 5, preprocessor=None) -> dict:
        """
        Returns search results AND shows which query terms drove the scores.
        Useful for the analysis section of the lab notebook.
        """
        results = self.search(query, top_k, preprocessor=preprocessor)

        if preprocessor is not None:
            query_tokens = preprocessor.tokenize(query)
        else:
            query_tokens = query.lower().split()

        # IDF scores for query terms (what BM25 is weighting by)
        term_idf = {}
        for token in query_tokens:
            if token in self.bm25.idf:
                term_idf[token] = round(float(self.bm25.idf[token]), 3)

        return {
            "query": query,
            "query_tokens": query_tokens,
            "term_idf_weights": term_idf,
            "results": results,
            "explanation": (
                f"Query tokenized to: {query_tokens}. "
                f"Rare terms (high IDF) like {max(term_idf, key=term_idf.get, default='N/A')} "
                f"drive the ranking."
            ),
        }

    # ── Persistence ──────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save the index to disk. Corpus texts are large — expect ~500MB for 500K docs."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "bm25": self.bm25,
                "corpus_texts": self.corpus_texts,
                "corpus_tokens": self.corpus_tokens,
                "corpus_sentiments": self.corpus_sentiments,
                "k1": self.k1,
                "b": self.b,
            }, f)
        logger.info(f"BM25 index saved to {path}")

    @classmethod
    def load(cls, path: str) -> "BM25SearchEngine":
        with open(path, "rb") as f:
            data = pickle.load(f)
        engine = cls(k1=data["k1"], b=data["b"])
        engine.bm25 = data["bm25"]
        engine.corpus_texts = data["corpus_texts"]
        engine.corpus_tokens = data["corpus_tokens"]
        engine.corpus_sentiments = data["corpus_sentiments"]
        engine.is_built = True
        logger.info(f"BM25 index loaded: {len(engine.corpus_texts):,} documents")
        return engine
