"""Fixed design. No hyperparameter selection on the held-out authors."""

from __future__ import annotations

from math import sqrt

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from .dataset import BLOCKS, DIMS
from .metrics import SEED


def designs():
    return {
        "full": BLOCKS,
        "without_judge": tuple(k for k in BLOCKS if k != "judge"),
        "without_history": tuple(k for k in BLOCKS if k != "history"),
        "without_pixels": tuple(k for k in BLOCKS if k != "pixels"),
        "history": ("history",),
        "context": ("time", "media", "trend", "history"),
        "gemma": ("gemma",),
        "judge": ("judge",),
    }


def alternatives():
    return {
        "elastic_net": ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000),
        "svr": SVR(kernel="rbf", C=1.0, gamma="scale", epsilon=0.1),
        "random_forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=4, max_features=0.5, random_state=SEED, n_jobs=1
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            min_samples_leaf=10,
            max_depth=2,
            random_state=SEED,
        ),
    }


def transform(X, train, test):
    blocks = {}
    for name, matrix in zip(BLOCKS, np.split(X, np.cumsum(DIMS)[:-1], axis=1), strict=True):
        a, b = matrix[train], matrix[test]
        if name not in ("gemma", "pixels"):
            scaler = StandardScaler().fit(a)
            a, b = (scaler.transform(m) / sqrt(m.shape[1]) for m in (a, b))
        blocks[name] = (a, b)
    return blocks


def splits(data, discovery):
    train = np.flatnonzero(~data.new)
    if not discovery:
        yield train, np.flatnonzero(data.new)
        return
    folds = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for i, j in folds.split(train, groups=data.groups[train]):
        yield train[i], train[j]


def fit_split(blocks, y_train, extended):
    preds = {}
    target = np.log1p(y_train.astype(float))
    for name, use in designs().items():
        x, z = (np.hstack([blocks[k][j] for k in use]) for j in (0, 1))
        model = Ridge(alpha=1.0, solver="lsqr", tol=1e-6)
        preds[name] = model.fit(x, target).predict(z)
        if name == "full" and extended:
            for k, estimator in alternatives().items():
                preds[k] = estimator.fit(x, target).predict(z)
    preds["median"] = np.full(len(preds["full"]), np.log1p(np.median(y_train)))
    return preds


def predict(data, discovery=False, extended=False):
    idx = np.flatnonzero(~data.new if discovery else data.new)
    raw = {}
    visited = np.zeros(len(data.y), dtype=int)
    with threadpool_limits(limits=1):
        for tr, te in splits(data, discovery):
            if set(data.groups[tr]) & set(data.groups[te]):
                raise ValueError("Author leakage")
            blocks = transform(data.X, tr, te)
            estimates = fit_split(blocks, data.y[tr], extended)
            visited[te] += 1
            for name, values in estimates.items():
                raw.setdefault(name, np.full(len(data.y), np.nan))[te] = values
    if not (visited[idx] == 1).all() or visited.sum() != len(idx):
        raise ValueError("Evaluation rows must be predicted exactly once")
    raw = {k: v[idx] for k, v in raw.items()}
    counts = {k: np.maximum(0.0, np.rint(np.expm1(v))) for k, v in raw.items()}
    if any(not np.isfinite(v).all() for v in counts.values()):
        raise ValueError("Nonfinite prediction")
    return idx, counts, raw
