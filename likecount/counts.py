"""Predict integer like counts on every post from held-out authors."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

import numpy as np

from .dataset import load_custom, load_snapshot, synthetic
from .models import MODELS, SEEDS, fit

REPORT = Path(__file__).resolve().parents[1] / "reports/counts.json"


def to_counts(scores):
    """Undo the log transform, round ties to even and clip below zero."""
    with np.errstate(over="raise", invalid="raise"):
        values = np.maximum(0, np.rint(np.expm1(scores)))
    if not np.isfinite(scores).all() or not np.isfinite(values).all():
        raise ValueError("Nonfinite prediction")
    return [int(v) for v in values]


def predict(data):
    weights, logs = fit(data)
    predictions = {"median": [weights["median"]] * int(data.new.sum())}
    predictions.update({name: to_counts(values) for name, values in logs.items()})
    return predictions, weights


def summarize(actual, estimates):
    """Closed factor-of-two interval, including only a prediction of 0 at truth 0."""
    actual = [int(v) for v in actual]
    estimates = [int(v) for v in estimates]
    pairs = list(zip(actual, estimates, strict=True))
    if not pairs or min(actual) < 0 or min(estimates) < 0:
        raise ValueError("Expected nonempty nonnegative counts")
    errors = [abs(y - p) for y, p in pairs]
    n = len(errors)
    middle = median(errors)
    ordered = sorted(errors)
    side = (n - 1) // 2
    within = sum(y <= 2 * p and p <= 2 * y for y, p in pairs)
    return {
        "mae": sum(errors) / n,
        "median_ae": middle,
        "within_factor2_rate": within / n,
        "sum_abs_error": sum(errors),
        "sum_abs_error_outside_center": sum(ordered[:side]) + sum(ordered[n - side :]),
        "within_factor2": within,
        "max_prediction": max(estimates),
        "predicted_at_least_1000": sum(p >= 1000 for p in estimates),
        "below_median_ae": sum(e < middle for e in errors),
        "equal_median_ae": errors.count(middle),
    }


def evaluate(data, source):
    tr, te = np.flatnonzero(~data.new), np.flatnonzero(data.new)
    predictions, weights = predict(data)
    y = data.y[te]
    result = {
        "source": source,
        "training": {
            "posts": len(tr),
            "authors": len(set(data.groups[tr])),
            "median_likes": float(np.median(data.y[tr])),
        },
        "evaluation": {
            "posts": len(te),
            "authors": len(set(data.groups[te])),
            "max_likes": int(y.max()),
            "at_least_1000": int(np.count_nonzero(y >= 1000)),
        },
        "seeds": list(SEEDS),
        "models": {k: summarize(y, p) for k, p in predictions.items()},
    }
    audit(result)
    return result, weights


def audit(report):
    """Recompute all three metrics and check median rank bounds from aggregate statistics."""
    tr, te = report["training"], report["evaluation"]
    n = te["posts"]
    names = set(MODELS)
    if report["source"] == "frozen":
        if (tr["posts"], tr["authors"], n, te["authors"]) != (507, 178, 751, 275):
            raise ValueError("Frozen cohort mismatch")
    elif report["source"] not in ("custom", "synthetic"):
        raise ValueError("Unknown data source")
    if set(report["models"]) != names or report["seeds"] != list(SEEDS):
        raise ValueError("Unexpected model or seed set")
    for group in (tr, te):
        if not 1 <= group["authors"] <= group["posts"]:
            raise ValueError("Invalid author count")
    if not 0 <= tr["median_likes"] < np.inf:
        raise ValueError("Invalid training median")
    if not (0 <= te["at_least_1000"] <= n and te["max_likes"] >= 0):
        raise ValueError("Invalid observed counts")
    if bool(te["at_least_1000"]) != (te["max_likes"] >= 1000):
        raise ValueError("Observed tail inconsistent with maximum")
    for name, m in report["models"].items():
        for key in (
            "sum_abs_error",
            "sum_abs_error_outside_center",
            "within_factor2",
            "max_prediction",
            "predicted_at_least_1000",
            "below_median_ae",
            "equal_median_ae",
        ):
            if type(m[key]) is not int or m[key] < 0:
                raise ValueError(f"Invalid {key} for {name}")
        if m["within_factor2"] > n or m["predicted_at_least_1000"] > n:
            raise ValueError("Invalid aggregate count")
        if bool(m["predicted_at_least_1000"]) != (m["max_prediction"] >= 1000):
            raise ValueError("Predicted tail inconsistent with maximum")
        if name == "median" and m["max_prediction"] != round(tr["median_likes"]):
            raise ValueError("Median baseline must use training labels")
        for key, total in (("mae", "sum_abs_error"), ("within_factor2_rate", "within_factor2")):
            if not isclose(m[key], m[total] / n, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Inconsistent {key} for {name}")
        med = m["median_ae"]
        # Subtract both sides of the sorted error list to recover the center.
        center_total = m["sum_abs_error"] - m["sum_abs_error_outside_center"]
        if med != center_total / (1 if n % 2 else 2):
            raise ValueError(f"Inconsistent median absolute error for {name}")
        below, equal = m["below_median_ae"], m["equal_median_ae"]
        if (
            not isfinite(med)
            or med < 0
            or (med * 2) % 1
            or (equal and med % 1)
            or below + equal > n
            or below > n // 2
            or n - below - equal > n // 2
            or (med == 0 and below)
            or m["sum_abs_error"] < med * (n - below)
        ):
            raise ValueError(f"Invalid median or rank bounds for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_mutually_exclusive_group()
    cmd.add_argument("--study", type=Path, help="Frozen study directory")
    cmd.add_argument("--custom", type=Path, help="Feature matrix (.npz)")
    cmd.add_argument(
        "--audit", action="store_true", help="Check published aggregates without torch"
    )
    parser.add_argument("--out", type=Path, help="New aggregate report file")
    parser.add_argument("--export", type=Path, help="New weights JSON for the frozen study")
    args = parser.parse_args()
    if args.export and not args.study:
        parser.error("--export requires --study")
    if args.audit:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        audit(report)
        print("Checked MAE, median AE, factor-of-two rates, rank bounds and totals.")
    elif args.study:
        report, weights = evaluate(load_snapshot(args.study), "frozen")
        if args.export:
            if report != json.loads(REPORT.read_text(encoding="utf-8")):
                raise ValueError("Recomputed results differ from the published study")
            with args.export.open("x", encoding="utf-8") as stream:
                json.dump(weights, stream, separators=(",", ":"), allow_nan=False)
                stream.write("\n")
    elif args.custom:
        report, _ = evaluate(load_custom(args.custom), "custom")
    else:
        report, _ = evaluate(synthetic(), "synthetic")
    print(report["source"], report["training"], "->", report["evaluation"])
    for name, m in report["models"].items():
        print(
            f"{name:16} MAE {m['mae']:9.2f}  median AE {m['median_ae']:7.1f}  "
            f"within 2x {m['within_factor2_rate']:.2%} ({m['within_factor2']})"
        )
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
