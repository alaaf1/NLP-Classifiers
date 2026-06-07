"""
src/vectorizers.py

Factory functions that read params from Hydra cfg so every
experiment variation is controlled from configs/train.yaml.
"""

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def get_bow(cfg=None):
    params = {}
    if cfg is not None:
        params = dict(cfg.vectorizer_params.bow)
    else:
        params = {"max_features": 25000}
    return CountVectorizer(**params)


def get_tfidf(cfg=None):
    params = {}
    if cfg is not None:
        params = dict(cfg.vectorizer_params.tfidf)
    else:
        params = {"max_features": 25000, "sublinear_tf": True}
    return TfidfVectorizer(**params)


def get_vectorizer(name: str, cfg=None):
    builders = {"bow": get_bow, "tfidf": get_tfidf}
    if name not in builders:
        raise ValueError(f"Unknown vectorizer '{name}'. Choose from: {list(builders)}")
    return builders[name](cfg)
