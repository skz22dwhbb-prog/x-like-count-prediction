"""Predict integer like counts on every post from held-out authors."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .dataset import BLOCKS, load_custom, load_snapshot, synthetic
from .encoding import embedding_prompt
from .learners import fit_scores
from .models import alternatives, fit_split, splits, transform

REPORT = Path(__file__).resolve().parents[1] / "reports/counts.json"
SEEDS = (42, 43, 44, 45, 46)
RIDGES = ("gemma", "full", "without_judge", "without_pixels")
MODELS = ("median", *RIDGES, "elastic_net", "mlp")


def tfidf_scores(train_texts, test_texts, y_train):
    """Estimate vocabulary and inverse document frequencies on training posts alone."""

    def clean(text):
        return embedding_prompt(text).removeprefix("title: none | text: ")

    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    x = vectorizer.fit_transform(clean(t) for t in train_texts)
    z = vectorizer.transform(clean(t) for t in test_texts)
    model = Ridge(alpha=1.0, solver="lsqr", tol=1e-6)
    return model.fit(x, np.log1p(y_train.astype(float))).predict(z)


def to_counts(scores):
    """Undo the log transform, round ties to even and clip below zero."""
    with np.errstate(over="raise", invalid="raise"):
        values = np.maximum(0, np.rint(np.expm1(scores)))
    if not np.isfinite(scores).all() or not np.isfinite(values).all():
        raise ValueError("Nonfinite prediction")
    return [int(v) for v in values]


def predict(data, texts=None):
    """Fit using only training labels, without creating or selecting any pairs."""
    tr, te = next(splits(data, False))
    if set(data.groups[tr]) & set(data.groups[te]):
        raise ValueError("Author leakage")
    y = data.y[tr]
    blocks = transform(data.X, tr, te)
    x, z = (np.hstack([blocks[k][j] for k in BLOCKS]) for j in (0, 1))
    predictions = {"median": [round(float(np.median(y)))] * len(te)}
    with threadpool_limits(limits=1):
        if texts is not None:
            if len(texts) != len(data.X):
                raise ValueError("Expected one text per post")
            scores = tfidf_scores([texts[i] for i in tr], [texts[i] for i in te], y)
            predictions["tfidf"] = to_counts(scores)
        base = fit_split(blocks, y, extended=False)
        for name in RIDGES:
            predictions[name] = to_counts(base[name])
        elastic = alternatives()["elastic_net"].fit(x, np.log1p(y.astype(float)))
        predictions["elastic_net"] = to_counts(elastic.predict(z))
        runs = [fit_scores("mlp", x, y, data.groups[tr], z, seed=s) for s in SEEDS]
        predictions["mlp"] = to_counts(np.mean(runs, axis=0))
    return tr, te, predictions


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


def evaluate(data, source, texts=None):
    tr, te, predictions = predict(data, texts)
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
    return result


def audit(report):
    """Recompute all three metrics and check median rank bounds from aggregate statistics."""
    tr, te = report["training"], report["evaluation"]
    n = te["posts"]
    names = set(MODELS)
    if report["source"] == "frozen":
        names.add("tfidf")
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
    args = parser.parse_args()
    if args.audit:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        audit(report)
        print("Checked MAE, median AE, factor-of-two rates, rank bounds and totals.")
    elif args.study:
        data = load_snapshot(args.study)
        with (args.study / "data/sample_all.jsonl").open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if [r["post_id"] for r in rows] != data.key.tolist():
            raise ValueError("Text row alignment mismatch")
        report = evaluate(data, "frozen", [r["text"] for r in rows])
    elif args.custom:
        report = evaluate(load_custom(args.custom), "custom")
    else:
        report = evaluate(synthetic(), "synthetic")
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
