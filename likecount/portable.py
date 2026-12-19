"""Train a text-only Ridge regression for the offline count demo."""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .dataset import load_snapshot


def style(text):
    """Count Unicode code points after NFKC and line-ending normalization."""
    value = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    s = value.strip(" \t\n\v\f\u0085\u2028\u2029\ufeff")
    n = len(s)
    if not n:
        raise ValueError("Enter a nonempty post")
    return [
        n,
        s.count("\n"),
        s.count("。"),
        s.count("、"),
        int("?" in s),
        int("!" in s),
        int(any(c in s for c in "「」『』")),
        int("..." in s),
        len(re.findall("[ぁ-ゖ]", s)) / n,
        len(re.findall("[ァ-ヺー]", s)) / n,
        len(re.findall("[\u3400-\u4dbf\u4e00-\u9fff]", s)) / n,
        len(re.findall("[A-Za-z0-9]", s)) / n,
        len(re.findall("[ \t]", s)) / n,
        int(s.endswith("。")),
    ]


def summarize(y, predictions):
    errors = np.abs(predictions - y)
    within = (y / 2 <= predictions) & (predictions <= 2.0 * y)
    return {
        "mae": float(errors.mean()),
        "median_ae": float(np.median(errors)),
        "within_factor2": int(within.sum()),
        "within_factor2_rate": float(within.mean()),
    }


def build(data, texts):
    """Use all eligible posts. Fit the scaler and coefficients on training rows only."""
    if len(texts) != len(data.y):
        raise ValueError("Need one text per row")
    text_only = data.X[:, 781] == 0
    train = np.flatnonzero(~data.new & text_only)
    test = np.flatnonzero(data.new & text_only)
    if not len(train) or not len(test):
        raise ValueError("Need text-only training and evaluation rows")
    x = np.array([style(texts[i]) for i in train], dtype=float)
    z = np.array([style(texts[i]) for i in test], dtype=float)
    scaler = StandardScaler().fit(x)
    model = Ridge(alpha=1.0, solver="lsqr", tol=1e-6)
    model.fit(scaler.transform(x), np.log1p(data.y[train].astype(float)))
    predictions = np.maximum(0, np.rint(np.expm1(model.predict(scaler.transform(z)))))
    baseline = np.full(len(test), np.rint(np.median(data.y[train])))
    return {
        "training": {
            "posts": len(train),
            "authors": len(set(data.groups[train])),
            "max_length": int(x[:, 0].max()),
        },
        "evaluation": {
            "posts": len(test),
            "authors": len(set(data.groups[test])),
            "ridge": summarize(data.y[test], predictions),
            "baseline": summarize(data.y[test], baseline),
        },
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": model.coef_.tolist(),
        "intercept": float(model.intercept_),
    }


def snapshot(folder):
    data = load_snapshot(folder)
    with (folder / "data/sample_all.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if [r["post_id"] for r in rows] != data.key.tolist():
        raise ValueError("Misaligned source")
    result = build(data, [r["text"] for r in rows])
    if result["training"]["posts"] != 368 or result["evaluation"]["posts"] != 572:
        raise ValueError("Unexpected text-only cohort sizes")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Frozen snapshot directory")
    parser.add_argument("--out", type=Path, required=True, help="New JS file")
    args = parser.parse_args()
    result = snapshot(args.folder)
    payload = json.dumps(result, indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as output:
        output.write(f"globalThis.LikeCountModel = {payload};\n")
    print("Training", result["training"])
    print("Evaluation", result["evaluation"])


if __name__ == "__main__":
    main()
