"""Evaluation and privacy boundary: only aggregate counts and metrics leave this module."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .metrics import RESAMPLES, SEED, compare, contingency, metrics, pair_points
from .models import predict


def evaluate(data, *, label, discovery=False, extended=False):
    idx, predictions, raw = predict(data, discovery, extended)
    y = data.y[idx]
    candidate_ids = data.candidates(idx)
    # idx is sorted; pair indices below address the evaluated cohort only.
    candidates = np.searchsorted(idx, candidate_ids)
    pairs = candidates[y[candidates[:, 0]] != y[candidates[:, 1]]]
    if len(pairs) == 0:
        raise ValueError("No distinct-outcome pairs")
    a, b = pairs.T

    def contrast(group, models=predictions):
        full = pair_points(y, models["full"], group)
        reduced = pair_points(y, models["without_judge"], group)
        return compare(contingency(full, reduced))

    image = data.X[idx, 781].astype(bool)
    near = np.abs(data.age[idx] - 48) <= 6
    groups = {
        "both_text": ~image[a] & ~image[b],
        "same_format": image[a] == image[b],
        "both_42_to_54_hours": near[a] & near[b],
    }
    slices = {k: contrast(pairs[v]) for k, v in groups.items() if v.any()}
    slices["before_rounding"] = contrast(pairs, raw)
    all_metrics = {k: metrics(y, v, pairs) for k, v in predictions.items()}
    history = data.X[idx, 786:794]
    result = {
        "source": label,
        "evaluation": "old_group_cv" if discovery else "author_holdout",
        "training_pool": int((~data.new).sum()),
        "training_pool_authors": len(set(data.groups[~data.new])),
        "n_posts": len(idx),
        "n_authors": len(set(data.groups[idx])),
        "candidate_pairs": len(candidates),
        "actual_ties": len(candidates) - len(pairs),
        "constant_history_pairs": int(np.all(history[a] == history[b], axis=1).sum()),
        "n_images": int(image.sum()),
        "seed": SEED,
        "resamples": RESAMPLES,
        "primary": contrast(pairs),
        "models": all_metrics,
        "secondary": slices,
        "tail_diagnostic": {
            "actual_ge_1000": int(np.sum(y >= 1000)),
            "predicted_ge_1000": int(np.sum(predictions["full"] >= 1000)),
            "max_predicted": int(predictions["full"].max()),
        },
    }
    if label == "frozen":
        expected = (507, 178, 168, 158) if discovery else (751, 275, 255, 237)
        if (len(idx), result["n_authors"], len(candidates), len(pairs)) != expected:
            raise ValueError("Frozen cohort size mismatch")
    audit(result)
    return result


def audit(result):
    """Recompute from joint tables, without access to labels or posts."""
    for block in [result["primary"], *result["secondary"].values()]:
        computed = compare(block["table"])
        if set(computed) != set(block):
            raise ValueError("Incomplete comparison")
        for name, value in computed.items():
            if name == "decision":
                if block[name] != value:
                    raise ValueError("Decision changed")
            else:
                np.testing.assert_allclose(value, block[name], rtol=0, atol=1e-12)
    stats = result["primary"]
    n = stats["n"]
    if n != result["candidate_pairs"] - result["actual_ties"]:
        raise ValueError("Pair total changed")
    for name, item in result["models"].items():
        accuracy = (item["pair_correct"] + item["pair_ties"] / 2) / n
        np.testing.assert_allclose(accuracy, item["pair_accuracy"])
        if name in ("full", "without_judge"):
            np.testing.assert_allclose(accuracy, stats[name])
            axis = 1 if name == "full" else 0
            counts = np.asarray(stats["table"]).sum(axis=axis)
            if list(counts[1:]) != [item["pair_ties"], item["pair_correct"]]:
                raise ValueError("Marginals changed")
    if result["seed"] != SEED or result["resamples"] != RESAMPLES:
        raise ValueError("Bootstrap settings changed")


def read_report(path: Path):
    report = json.loads(path.read_text(encoding="utf-8"))
    audit(report)
    return report


def describe(result):
    p = result["primary"]
    lo, hi = p["ci95"]
    return (
        f"{result['source']} | {result['evaluation']} | {result['n_posts']} posts, "
        f"{result['n_authors']} authors, {p['n']} pairs\n"
        f"Full {p['full']:.2%} vs no judge {p['without_judge']:.2%} | "
        f"delta {p['delta'] * 100:+.2f} pp, 95% CI [{lo * 100:+.2f}, {hi * 100:+.2f}] pp\n"
        f"paired sign-flip p = {p['p_two_sided']:.4f} | {p['decision']}"
    )
