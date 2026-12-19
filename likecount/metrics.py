"""Paired comparisons. One author contributes one pair, not two independent samples."""

from math import ceil, comb

import numpy as np
from scipy.stats import spearmanr

SEED = 42
RESAMPLES = 20_000
POINTS = np.array([0.0, 0.5, 1.0])


def pair_points(y, prediction, pairs):
    """Return 0, 1/2 or 1 per pair. Outcomes tied in truth are not scoreable."""
    a, b = pairs.T
    if np.any(y[a] == y[b]):
        raise ValueError("Exclude observed ties before scoring")
    tied = prediction[a] == prediction[b]
    correct = (prediction[a] > prediction[b]) == (y[a] > y[b])
    return np.where(tied, 0.5, correct.astype(float))


def contingency(first, second):
    """Rows = first model, columns = second. Order on both axes: wrong, tie, correct."""
    table = np.zeros((3, 3), dtype=int)
    np.add.at(table, ((first * 2).astype(int), (second * 2).astype(int)), 1)
    return table.tolist()


def permutation_p(table):
    """Exact two-sided paired sign-flip test. Integer units are half-points.

    With h half-point and f full-point differences, positive signs among each
    group are Binomial(h, .5) and Binomial(f, .5) under exchangeability.
    Zero differences cancel; no Monte Carlo p-values or independent-sample tests.
    """
    h = int(table[1, 0] + table[1, 2] + table[0, 1] + table[2, 1])
    f = int(table[2, 0] + table[0, 2])
    target = abs(int(np.sum(table * np.subtract.outer(range(3), range(3)))))
    ways = sum(
        comb(h, i) * comb(f, j)
        for i in range(h + 1)
        for j in range(f + 1)
        if abs(2 * i - h + 4 * j - 2 * f) >= target
    )
    return ways / (2 ** (h + f))


def compare(counts):
    table = np.asarray(counts)
    if (
        table.shape != (3, 3)
        or not np.issubdtype(table.dtype, np.integer)
        or np.any(table < 0)
        or table.sum() == 0
    ):
        raise ValueError("Need a nonempty 3 by 3 table of non-negative integer counts")
    n = int(table.sum())
    # A multinomial draw over the nine joint outcomes is the author bootstrap
    # with author names removed. Never resample the models separately.
    draws = np.random.default_rng(SEED).multinomial(n, table.ravel() / n, RESAMPLES)
    delta = np.subtract.outer(POINTS, POINTS)
    simulated = (draws * delta.ravel()).sum(axis=1) / n
    low, high = np.quantile(simulated, [0.025, 0.975])
    return {
        "table": table.tolist(),
        "n": n,
        "full": float(table.sum(axis=1) @ POINTS / n),
        "without_judge": float(table.sum(axis=0) @ POINTS / n),
        "delta": float(np.sum(table * delta) / n),
        "ci95": [float(low), float(high)],
        "p_two_sided": permutation_p(table),
        "decision": ("improved" if low > 0 else "worse" if high < 0 else "inconclusive"),
    }


def top_overlap(y, prediction):
    k = ceil(0.1 * len(y))

    def weights(x):
        cut = np.sort(x)[-k]
        share = (k - np.count_nonzero(x > cut)) / np.count_nonzero(x == cut)
        return np.where(x > cut, 1.0, np.where(x == cut, share, 0.0))

    return float(weights(y) @ weights(prediction) / k)


def metrics(y, prediction, pairs):
    errors = np.abs(y - prediction)
    scores = pair_points(y, prediction, pairs)
    rho = None
    if np.ptp(prediction) and np.ptp(y):
        rho = float(spearmanr(y, prediction).statistic)
    return {
        "mae": float(errors.mean()),
        "median_ae": float(np.median(errors)),
        "spearman": rho,
        "top10_overlap": top_overlap(y, prediction),
        "pair_accuracy": float(scores.mean()),
        "pair_ties": int((scores == 0.5).sum()),
        "pair_correct": int((scores == 1).sum()),
    }
