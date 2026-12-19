"""Within-author learning to rank and a pointwise neural comparison."""

from collections import defaultdict
from itertools import combinations

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


def _labels(y, groups):
    y, groups = np.asarray(y), np.asarray(groups)
    if y.ndim != 1 or y.shape != groups.shape:
        raise ValueError("Expected one outcome and one author per post")
    if y.dtype.kind not in "iuf" or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Expected finite nonnegative counts")
    return y, groups


def make_pairs(y, groups):
    """Return winner, loser and author-balanced weight for each untied training pair."""
    y, groups = _labels(y, groups)
    posts = defaultdict(list)
    for i, author in enumerate(groups):
        posts[author].append(i)

    pairs, weights = [], []
    for indices in posts.values():
        start = len(pairs)
        for i, j in combinations(indices, 2):
            if y[i] != y[j]:
                pairs.append((i, j) if y[i] > y[j] else (j, i))
        n = len(pairs) - start
        if n:
            weights.extend([1 / n] * n)
    winners, losers = np.asarray(pairs, dtype=int).reshape(-1, 2).T
    return winners, losers, np.asarray(weights, dtype=float)


def _training_pairs(y, groups):
    pairs = make_pairs(y, groups)
    if not len(pairs[0]):
        raise ValueError("Ranking needs an untied within-author training pair")
    return pairs


def fit_pairwise(x, y, groups):
    """Fit the linear ranker on preprocessed rows, exposing its weights for export."""
    x = np.asarray(x, dtype=float)
    winner, loser, weight = _training_pairs(y, groups)
    if x.ndim != 2 or len(x) != len(y) or not np.isfinite(x).all():
        raise ValueError("Expected a finite feature matrix aligned with labels")
    diff = x[winner] - x[loser]
    # Both orientations supply the two labels without doubling a pair's influence.
    targets = np.concatenate((np.ones(len(diff)), np.zeros(len(diff))))
    estimator = LogisticRegression(C=1, fit_intercept=False, solver="lbfgs", max_iter=2000)
    with threadpool_limits(limits=1):
        estimator.fit(np.vstack((diff, -diff)), targets, sample_weight=np.tile(weight / 2, 2))
    return estimator


def _neural(x, y, z, pairs, seed):
    try:
        import torch
        from torch import nn
    except ModuleNotFoundError as exc:
        raise ImportError("Install PyTorch to run ranknet and mlp") from exc

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(int(seed))
            x = torch.tensor(x, dtype=torch.float32)
            z = torch.tensor(z, dtype=torch.float32)
            model = nn.Sequential(
                nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1)
            ).float()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)

            if pairs is None:
                values = np.log1p(y.astype(float))
                center, spread = values.mean(), values.std()
                if spread == 0:
                    return np.full(len(z), center)
                target = torch.tensor((values - center) / spread, dtype=torch.float32)
            else:
                winner, loser, weight = (torch.tensor(a) for a in pairs)
                weight = weight.float()

            for _ in range(60):
                optimizer.zero_grad(set_to_none=True)
                scores = model(x).squeeze(1)  # Reuse each post score across all its pairs.
                if pairs is None:
                    loss = nn.functional.mse_loss(scores, target)
                else:
                    losses = nn.functional.softplus(scores[loser] - scores[winner])
                    loss = (weight * losses).sum() / weight.sum()
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                scores = model(z).squeeze(1).numpy().astype(float)
            return scores * spread + center if pairs is None else scores
    finally:
        torch.set_num_threads(threads)


def fit_scores(kind, train_x, train_y, groups, test_x, *, seed=42):
    """Fit on scaled training rows. Return log1p estimates (mlp) or ordinal scores."""
    if kind not in ("pairwise", "ranknet", "mlp"):
        raise ValueError(f"Unknown learner: {kind}")
    x, z = np.asarray(train_x, dtype=float), np.asarray(test_x, dtype=float)
    y, groups = _labels(train_y, groups)
    if x.ndim != 2 or z.ndim != 2 or x.shape[1] != z.shape[1] or x.shape[0] != len(y):
        raise ValueError("Feature and label dimensions do not align")
    if not x.size or not z.size or not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("Expected nonempty finite feature matrices")

    if kind == "pairwise":
        scores = fit_pairwise(x, y, groups).decision_function(z)
    else:
        pairs = None if kind == "mlp" else _training_pairs(y, groups)
        scores = _neural(x, y, z, pairs, seed)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite model scores")
    return scores
