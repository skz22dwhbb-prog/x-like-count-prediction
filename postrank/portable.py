"""Train small, vocabulary-free rankers for the offline comparison page."""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from .dataset import load_snapshot
from .learners import fit_pairwise, make_pairs

TIE_TOLERANCE = 1e-12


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


def _train(x, y, author, train, pairs):
    scaler = StandardScaler().fit(x[train])
    model = fit_pairwise(scaler.transform(x[train]), y[train], author[train])
    a, b = pairs.T
    # Subtract first. The common centering terms cancel out.
    delta = ((x[a] - x[b]) / scaler.scale_) @ model.coef_[0]
    tied = np.abs(delta) <= TIE_TOLERANCE
    correct = int(np.sum(~tied & ((delta > 0) == (y[a] > y[b]))))
    ties = int(tied.sum())
    return {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": model.coef_[0].tolist(),
        "metrics": {
            "n": len(pairs),
            "correct": correct,
            "ties": ties,
            "accuracy": (correct + ties / 2) / len(pairs),
        },
    }


def build(data, texts):
    """Select pairs once, then restrict evaluation to the original text-only subset."""
    if len(texts) != len(data.y):
        raise ValueError("Need one text per row")
    is_text = data.X[:, 781] == 0
    train = np.flatnonzero(~data.new & is_text)
    selected = data.candidates(np.flatnonzero(data.new))
    a, b = selected.T
    pairs = selected[is_text[a] & is_text[b] & (data.y[a] != data.y[b])]
    if not len(pairs):
        raise ValueError("No eligible text-only test pairs")

    x = np.array([style(t) for t in texts], dtype=float)
    authors = data.groups
    winners, _, _ = make_pairs(data.y[train], authors[train])
    return {
        "training": {
            "posts": len(train),
            "authors": len(set(authors[train])),
            "pairedAuthors": len(set(authors[train][winners])),
            "pairs": len(winners),
        },
        "tolerance": TIE_TOLERANCE,
        "style": _train(x, data.y, authors, train, pairs),
        "rated": _train(np.column_stack([x, data.X[:, 768:776]]), data.y, authors, train, pairs),
    }


def snapshot(folder):
    data = load_snapshot(folder)
    with (folder / "data/sample_all.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if [r["post_id"] for r in rows] != data.key.tolist():
        raise ValueError("Misaligned source")
    result = build(data, [r["text"] for r in rows])
    if result["training"]["posts"] != 368 or result["style"]["metrics"]["n"] != 141:
        raise ValueError("Unexpected text-only cohort sizes")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Frozen snapshot directory")
    parser.add_argument("--out", type=Path, required=True, help="Output JS file")
    args = parser.parse_args()
    result = snapshot(args.folder)
    payload = json.dumps(result, indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as output:
        output.write(f"globalThis.PostRankModel = {payload};\n")
    print("Training", result["training"])
    for mode in ("style", "rated"):
        print(mode, result[mode]["metrics"])


if __name__ == "__main__":
    main()
