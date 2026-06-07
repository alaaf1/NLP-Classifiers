"""
src/preprocessing/text_preprocessor.py

Same interface as your original class, extended to:
  - Accept an OmegaConf DictConfig (from Hydra) directly via from_config()
  - Handle Amazon-specific HTML cleaning
  - Preserve negation words even when remove_stopwords=True
"""

import re
import html
import logging
from typing import Optional

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

logger = logging.getLogger(__name__)

for _r in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"corpora/{_r}")
    except LookupError:
        nltk.download(_r, quiet=True)

_NEGATIONS = frozenset([
    "not", "no", "never", "neither", "nobody", "nothing",
    "nowhere", "nor", "cannot", "cant", "wont", "dont",
    "didnt", "doesnt", "isnt", "wasnt", "wouldnt", "couldnt",
    "shouldnt", "hadnt", "hasnt", "havent",
])

_CONTRACTIONS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "won't": "will not",  "can't": "cannot",  "couldn't": "could not",
    "shouldn't": "should not", "wouldn't": "would not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not",
    "weren't": "were not", "haven't": "have not", "hasn't": "has not",
    "hadn't": "had not", "it's": "it is", "i'm": "i am",
    "i've": "i have", "i'll": "i will", "i'd": "i would",
    "you're": "you are", "they're": "they are", "we're": "we are",
    "that's": "that is", "there's": "there is",
}


class TextPreprocessor:
    """
    Configurable preprocessor that works for both Sentiment140 and Amazon.

    Usage (plain kwargs — same as your original):
        prep = TextPreprocessor(use_stemming=True)
        cleaned = prep.clean(raw_text)          # str  → for sklearn vectorizers
        tokens  = prep.tokenize(raw_text)       # list → for Word2Vec / BM25

    Usage (Hydra DictConfig):
        prep = TextPreprocessor.from_config(cfg.preprocessing, dataset=cfg.train.dataset)
    """

    def __init__(
        self,
        remove_stopwords: bool = True,
        use_stemming: bool = False,
        use_lemmatization: bool = True,
        min_token_length: int = 2,
        preserve_negations: bool = True,
        dataset: str = "sentiment140",
    ):
        self.remove_stopwords = remove_stopwords
        self.use_stemming = use_stemming
        self.use_lemmatization = use_lemmatization
        self.min_token_length = min_token_length
        self.preserve_negations = preserve_negations
        self.dataset = dataset

        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()

        base_stops = set(stopwords.words("english"))
        if preserve_negations:
            base_stops -= _NEGATIONS
        self._stop_words = base_stops

    @classmethod
    def from_config(cls, cfg, dataset: str = "sentiment140") -> "TextPreprocessor":
        """Build from a Hydra DictConfig — called by every pipeline stage."""
        return cls(
            remove_stopwords=cfg.get("remove_stopwords", True),
            use_stemming=cfg.get("use_stemming", False),
            use_lemmatization=cfg.get("use_lemmatization", True),
            min_token_length=cfg.get("min_token_length", 2),
            preserve_negations=cfg.get("preserve_negations", True),
            dataset=dataset,
        )

    def clean(self, text: str) -> str:
        """str → str. Drop-in replacement for your original prep.clean()."""
        return " ".join(self.tokenize(text))

    def tokenize(self, text: str) -> list:
        """str → List[str]. Used by Word2Vec and BM25."""
        if not isinstance(text, str) or not text.strip():
            return []
        text = text.lower()
        text = self._clean_text(text)
        tokens = text.split()
        tokens = self._filter(tokens)
        tokens = self._transform(tokens)
        return tokens

    def as_params_dict(self) -> dict:
        """Flat dict for mlflow.log_params()."""
        return {
            "prep_remove_stopwords": self.remove_stopwords,
            "prep_use_stemming": self.use_stemming,
            "prep_use_lemmatization": self.use_lemmatization,
            "prep_min_token_length": self.min_token_length,
            "prep_preserve_negations": self.preserve_negations,
            "prep_dataset": self.dataset,
        }

    def _clean_text(self, text: str) -> str:
        if self.dataset == "amazon":
            text = re.sub(r"<[^>]+>", " ", text)
            text = html.unescape(text)
        for raw, expanded in _CONTRACTIONS.items():
            text = text.replace(raw, expanded)
        text = re.sub(r"http\S+|www\S+|https\S+", "", text)
        text = re.sub(r"@\w+", "", text)
        text = re.sub(r"#(\w+)", r"\1", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _filter(self, tokens: list) -> list:
        result = []
        for token in tokens:
            if len(token) < self.min_token_length:
                continue
            if self.remove_stopwords and token in self._stop_words:
                continue
            result.append(token)
        return result

    def _transform(self, tokens: list) -> list:
        if self.use_stemming:
            return [self.stemmer.stem(t) for t in tokens]
        if self.use_lemmatization:
            return [self.lemmatizer.lemmatize(t) for t in tokens]
        return tokens
