"""Input contract. No network access. The fixed study and the demo use the same scorer."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from .encoding import Observation, Post, embedding_prompt, encode

BLOCKS = ("gemma", "judge", "time", "media", "trend", "history", "pixels")
DIMS = (768, 8, 5, 3, 2, 8, 768)
FROZEN = {
    "results/features.npz": "484b6768e5d2a4a482b150c9939515320845c72c3843a3c6172866edf84f9517",
    "results/pairs.csv": "5ab4fed8fc26974b864415a55751006bc717a50fc3fadf83ca6a03bcdeba227e",
    "data/sample_all.jsonl": "fea614049cb233d8c636ebd002f766c63bc363ed80178ef4c9e7edcb0507db2a",
}


@dataclass(frozen=True)
class Dataset:
    X: np.ndarray
    y: np.ndarray
    author: np.ndarray
    key: np.ndarray
    age: np.ndarray
    new: np.ndarray

    def __post_init__(self):
        n = len(self.y)
        if self.X.shape != (n, sum(DIMS)) or not np.isfinite(self.X).all():
            raise ValueError("Need a finite matrix with 1,562 columns")
        if any(x.shape != (n,) for x in (self.key, self.y, self.age, self.new, self.author)):
            raise ValueError("Expected one value per post")
        if self.new.dtype != bool or not self.new.any() or self.new.all():
            raise ValueError("Two nonempty cohorts required")
        if self.key.dtype.kind != "U" or self.author.dtype.kind != "U":
            raise ValueError("Keys and authors must be Unicode strings")
        if len(set(self.key)) != n or "" in self.key or "" in self.author:
            raise ValueError("Missing author or key, or duplicate key")
        authors = self.groups
        if set(authors[self.new]) & set(authors[~self.new]):
            raise ValueError("Train/evaluation author overlap")
        if not ((self.age >= 24) & (self.age <= 168)).all():
            raise ValueError("Age outside [24,168] hours")
        if self.y.dtype.kind not in "iu" or (self.y < 0).any():
            raise ValueError("Expected nonnegative integer outcomes")
        if not np.isin(self.X[:, 768:776], np.arange(1, 11)).all():
            raise ValueError("Invalid judge ratings")
        if not np.isin(self.X[:, 781], [0, 1]).all() or self.X[:, 782].any():
            raise ValueError("Only text and still-image posts are supported")

    @property
    def groups(self):
        return np.array([a.strip().casefold() for a in self.author])

    def candidates(self, idx):
        """No outcomes consulted. Return global row indices."""
        posts = defaultdict(list)
        authors = self.groups
        for i in idx:
            posts[authors[i]].append(i)
        pairs = [
            sorted(v, key=lambda i: (abs(self.age[i] - 48), self.key[i]))[:2]
            for v in posts.values()
            if len(v) >= 2
        ]
        return np.asarray(pairs, dtype=int).reshape(-1, 2)


def load_snapshot(folder: Path):
    for name, expected in FROZEN.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input changed: {name}")
    rows = [
        json.loads(line)
        for line in (folder / "data/sample_all.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    keys = [r["post_id"] for r in rows]
    clean = [" ".join(embedding_prompt(r["text"]).casefold().split()) for r in rows]
    if len(rows) != 1258 or len(set(clean)) != len(rows):
        raise ValueError("Snapshot size or normalized-text uniqueness check failed")
    with np.load(folder / "results/features.npz", allow_pickle=False) as a:
        if (
            not a["complete"].all()
            or tuple(a["blocks"]) != BLOCKS
            or tuple(a["dims"]) != DIMS
            or a["post_id"].tolist() != keys
            or a["author"].tolist() != [r["author"].lower() for r in rows]
            or a["y"].tolist() != [r["likes"] for r in rows]
            or a["new"].tolist() != [False] * 507 + [True] * 751
        ):
            raise ValueError("Row alignment or schema mismatch")
        data = Dataset(
            a["X"],
            a["y"],
            a["author"],
            a["post_id"],
            np.array([r["age_h"] for r in rows]),
            a["new"],
        )
    with (folder / "results/pairs.csv").open(encoding="utf-8-sig", newline="") as f:
        pairs = list(csv.DictReader(f))
    selected = data.candidates(range(len(rows)))
    if len(selected) != len(pairs):
        raise ValueError("Different number of pairs")
    for (a, b), pair in zip(selected, pairs, strict=True):
        if (
            int(pair["row_a"]) != a
            or int(pair["row_b"]) != b
            or pair["post_a"] != "id_" + keys[a]
            or pair["post_b"] != "id_" + keys[b]
            or int(pair["actual_tie"]) != int(data.y[a] == data.y[b])
        ):
            raise ValueError("Pair alignment mismatch")
    return data


def load_custom(path):
    with np.load(path, allow_pickle=False) as a:
        return Dataset(**{name: a[name] for name in ("X", "y", "author", "key", "age", "new")})


def synthetic(seed=7):
    """Generated labels, ratings and vectors. Only exercises the pipeline."""
    rng = np.random.default_rng(seed)
    rows, counts, names, keys, age, flags = [], [], [], [], [], []
    start = datetime(2025, 1, 10, tzinfo=UTC)
    for i in range(48):
        name = f"fiction-{i}"
        reach = rng.normal(3, 1)
        prev = Observation(
            f"prev-{i}", name, start - timedelta(days=2), "ranked", int(np.exp(reach)), 5000
        )
        for j in range(3):
            key = f"fiction-{i}-{j}"
            image = bool(rng.integers(2))
            ratings = rng.integers(1, 11, size=8)
            post = Post(
                key,
                name,
                f"架空の猫の話 {i} 番の案 {j}",
                start + timedelta(hours=i + j),
                "image" if image else "text",
                int(image),
            )
            rows.append(
                encode(
                    post,
                    text_vector=rng.normal(size=768),
                    scores=ratings,
                    image_vector=rng.normal(size=768) if image else None,
                    history=[prev],
                )
            )
            # Artificial signal by design. This does not measure real LLM quality.
            counts.append(round(np.exp(reach + 0.12 * (ratings[1] - 5) + rng.normal(0, 0.8))))
            names.append(name)
            keys.append(key)
            flags.append(i >= 32)
            age.append([43, 50, 77][j])
    return Dataset(*(np.array(values) for values in (rows, counts, names, keys, age, flags)))
