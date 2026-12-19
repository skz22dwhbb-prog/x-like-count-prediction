"""Training-only preprocessing and regressors for the six count predictions."""

from hashlib import sha256
from math import sqrt

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .dataset import DIMS
from .encoding import embedding_prompt
from .learners import fit_mlp

SEEDS = (42, 43, 44, 45, 46)
MODELS = ("median", "tfidf", "gemma", "full", "elastic_net", "mlp")


def ridge():
    return Ridge(alpha=1.0, solver="lsqr", tol=1e-6)


def tfidf_scores(train_texts, test_texts, target):
    """Fit the vocabulary, IDF and ridge coefficients on training posts alone."""

    def clean(text):
        return embedding_prompt(text).removeprefix("title: none | text: ")

    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    x = vectorizer.fit_transform(clean(t) for t in train_texts)
    z = vectorizer.transform(clean(t) for t in test_texts)
    model = ridge().fit(x, target)

    # Use digests instead of storing literal n-grams. Guessed terms can still be checked.
    terms = {}
    idf = vectorizer.idf_
    for term, i in vectorizer.vocabulary_.items():
        key = sha256(term.encode("utf-8")).hexdigest()[:32]
        if key in terms:
            raise ValueError("Duplicate vocabulary key")
        terms[key] = [float(idf[i]), float(model.coef_[i])]
    # An insertion-ordered dictionary would retain first appearances in the corpus.
    return model.predict(z), {
        "intercept": float(model.intercept_),
        "terms": dict(sorted(terms.items())),
    }


def standardize(features, train, test):
    """Leave both embeddings alone. Standardize and balance the five smaller blocks."""
    x, z = features[train].astype(float), features[test].astype(float)
    mean, divisor = [], []
    start = DIMS[0]
    for width in DIMS[1:-1]:
        cols = slice(start, start + width)
        scaler = StandardScaler().fit(x[:, cols])
        for matrix in (x, z):
            matrix[:, cols] = scaler.transform(matrix[:, cols]) / sqrt(width)
        mean.extend(scaler.mean_.tolist())
        divisor.extend((scaler.scale_ * sqrt(width)).tolist())
        start += width
    return x, z, {"mean": mean, "divisor": divisor}


def fit(data):
    """Return fitted parameters and log-count predictions before integer conversion."""
    train, test = ~data.new, data.new
    y = data.y[train]
    target = np.log1p(y.astype(float))
    x, z, scale = standardize(data.X, train, test)
    weights = {"median": round(float(np.median(y))), "scale": scale}
    logs = {}
    with threadpool_limits(limits=1):
        logs["tfidf"], weights["tfidf"] = tfidf_scores(data.texts[train], data.texts[test], target)
        for name, width, estimator in (
            ("gemma", DIMS[0], ridge()),
            ("full", sum(DIMS), ridge()),
            ("elastic_net", sum(DIMS), ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000)),
        ):
            estimator.fit(x[:, :width], target)
            logs[name] = estimator.predict(z[:, :width])
            weights[name] = {
                "intercept": float(estimator.intercept_),
                "coef": estimator.coef_.tolist(),
            }
        logs["mlp"], weights["mlp"] = fit_mlp(x, target, z, SEEDS)
    return weights, logs
