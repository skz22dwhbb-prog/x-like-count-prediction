"""Exploratory comparison of count regression and within-author ranking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .dataset import BLOCKS, load_custom, load_snapshot, synthetic
from .learners import fit_scores, make_pairs
from .metrics import compare, contingency, pair_points
from .models import alternatives, splits, transform

SEEDS = (42, 43, 44, 45, 46)
REGRESSORS = ("ridge", "elastic_net", "mlp")
NEURAL = ("mlp", "ranknet")
REPORT = Path(__file__).resolve().parents[1] / "reports/ranking.json"


def train(data):
    """Keep test labels out of the entire training branch."""
    tr, te = next(splits(data, False))
    blocks = transform(data.X, tr, te)
    x, z = (np.hstack([blocks[key][i] for key in BLOCKS]) for i in (0, 1))
    y, groups = data.y[tr], data.groups[tr]
    wins, _, _ = make_pairs(y, groups)
    runs = {}
    with threadpool_limits(limits=1):
        for name, estimator in {
            "ridge": Ridge(alpha=1.0, solver="lsqr", tol=1e-6),
            "elastic_net": alternatives()["elastic_net"],
        }.items():
            runs[name] = [estimator.fit(x, np.log1p(y.astype(float))).predict(z)]
        runs["pairwise"] = [fit_scores("pairwise", x, y, groups, z)]
        for kind in NEURAL:
            runs[kind] = [fit_scores(kind, x, y, groups, z, seed=s) for s in SEEDS]
    info = {
        "posts": len(tr),
        "authors": len(set(groups)),
        "pairs": len(wins),
        "paired_authors": len(set(groups[wins])),
    }
    return te, info, runs


def paired_comparison(table):
    """Reuse the original paired bootstrap and use neutral labels for this contrast."""
    result = compare(table)
    return {
        "scores": result["table"],
        "accuracy": result["full"],
        "reference": result["without_judge"],
        "difference": result["delta"],
        "ci95": result["ci95"],
    }


def evaluate(data, source):
    te, info, runs = train(data)
    y = data.y[te]
    candidates = np.searchsorted(te, data.candidates(te))
    pairs = candidates[y[candidates[:, 0]] != y[candidates[:, 1]]]
    if not len(pairs):
        raise ValueError("No untied pairs to compare")
    text = (data.X[te, 781][pairs] == 0).all(axis=1)
    if source == "frozen" and (len(te), len(pairs), int(text.sum())) != (751, 237, 141):
        raise ValueError("Unexpected evaluation rows")
    baseline = pair_points(y, runs["ridge"][0], pairs)
    models = {}
    for name, scores in runs.items():
        score = np.mean(scores, axis=0)
        if not np.isfinite(score).all():
            raise ValueError("Nonfinite model score")
        pts = pair_points(y, score, pairs)
        result = paired_comparison(contingency(pts, baseline))
        result["both_text"] = (
            paired_comparison(contingency(pts[text], baseline[text])) if text.any() else None
        )
        if name in NEURAL:
            result["seed_accuracy"] = [float(pair_points(y, v, pairs).mean()) for v in scores]
        if name in REGRESSORS:
            counts = np.maximum(0, np.rint(np.expm1(score)))
            error = np.abs(y - counts)
            result["counts"] = {
                "mae": float(error.mean()),
                "median_ae": float(np.median(error)),
                "rounded_accuracy": float(pair_points(y, counts, pairs).mean()),
            }
        models[name] = result
    report = {
        "source": source,
        "training": info,
        "evaluation": {
            "posts": len(te),
            "authors": len(set(data.groups[te])),
            "candidates": len(candidates),
            "pairs": len(pairs),
            "both_text": int(text.sum()),
        },
        "seeds": list(SEEDS),
        "models": models,
    }
    audit(report)
    return report


def audit(report):
    """Check pair tables, totals and alignment with the reference."""
    if report["source"] == "frozen":
        if report["training"] != {
            "posts": 507,
            "authors": 178,
            "pairs": 467,
            "paired_authors": 165,
        }:
            raise ValueError("Training cohort mismatch")
        if report["evaluation"] != {
            "posts": 751,
            "authors": 275,
            "candidates": 255,
            "pairs": 237,
            "both_text": 141,
        }:
            raise ValueError("Evaluation cohort mismatch")
    elif report["source"] not in ("synthetic", "custom"):
        raise ValueError("Unknown source")
    expected = {"ridge", "elastic_net", "pairwise", "mlp", "ranknet"}
    if set(report["models"]) != expected or report["seeds"] != list(SEEDS):
        raise ValueError("Unexpected model or seed set")
    for name, result in report["models"].items():
        if (name in REGRESSORS) != ("counts" in result):
            raise ValueError("Do not turn rank scores into counts")
        if name in NEURAL:
            rates = result["seed_accuracy"]
            if len(rates) != len(SEEDS) or not all(0 <= rate <= 1 for rate in rates):
                raise ValueError("Missing or invalid run")
        if name in REGRESSORS:
            counts = result["counts"]
            if not 0 <= counts["rounded_accuracy"] <= 1 or not all(
                0 <= counts[k] < np.inf for k in ("mae", "median_ae")
            ):
                raise ValueError("Invalid count metrics")
        for group in ("pairs", "both_text"):
            item = result if group == "pairs" else result[group]
            base = report["models"]["ridge"]
            base = base if group == "pairs" else base[group]
            n = report["evaluation"][group]
            if n == 0 and item is None:
                continue
            table = np.array(item["scores"])
            if table.sum() != n:
                raise ValueError("Pair count mismatch")
            if group == "both_text" and np.any(table > np.array(result["scores"])):
                raise ValueError("Text-only table must be a subset")
            np.testing.assert_array_equal(table.sum(axis=0), np.sum(base["scores"], axis=0))
            for k, val in paired_comparison(table).items():
                np.testing.assert_allclose(item[k], val, rtol=0, atol=1e-12)
            if name == "ridge" and np.trace(table) != n:
                raise ValueError("Reference model must agree with itself")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    command = p.add_mutually_exclusive_group()
    command.add_argument("--study", type=Path, help="frozen snapshot directory")
    command.add_argument("--custom", type=Path, help="user dataset (.npz)")
    command.add_argument(
        "--audit", action="store_true", help="check public joint tables, no torch needed"
    )
    p.add_argument("--out", type=Path, help="new aggregate results file")
    args = p.parse_args()
    if args.audit:
        result = json.loads(REPORT.read_text(encoding="utf-8"))
        audit(result)
        print("Checked aggregate pair counts, rates and paired intervals.")
    elif args.study:
        result = evaluate(load_snapshot(args.study), "frozen")
    elif args.custom:
        result = evaluate(load_custom(args.custom), "custom")
    else:
        result = evaluate(synthetic(), "synthetic")
    print(result["source"], result["training"], "->", result["evaluation"])
    for key, item in result["models"].items():
        print(f"{key:14} {item['accuracy']:6.2%}  vs Ridge {100 * item['difference']:+.2f} pp")
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
