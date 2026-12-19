"""Construct one unscaled post row from observation-time-safe inputs, offline."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

JST = timezone(timedelta(hours=9))
AXES = ("意外性", "共感性", "独創性", "情景", "言葉のセンス", "簡潔さ", "オチ", "拡散意向")


@dataclass(frozen=True)
class Post:
    """A post at publication. No reaction counts of the target are accepted."""

    key: str
    author: str
    text: str
    posted_at: datetime
    kind: Literal["text", "image", "video"] = "text"
    attachments: int = 0

    def __post_init__(self) -> None:
        if not self.key or not self.author or self.posted_at.utcoffset() is None:
            raise ValueError("Provide an ID, author and timezone-aware posting time")
        if self.kind not in ("text", "image", "video"):
            raise ValueError("Unknown media type")
        if not isinstance(self.attachments, int) or self.attachments < 0:
            raise ValueError("Expected a nonnegative integer attachment count")
        if (self.kind == "text") != (self.attachments == 0):
            raise ValueError("Attachment count does not match the media type")


@dataclass(frozen=True)
class Observation:
    """Reaction snapshot of a prior post. Use the time the counts became known."""

    key: str
    author: str
    observed_at: datetime
    source: Literal["ordinary", "ranked"]
    likes: int
    views: int

    def __post_init__(self) -> None:
        if not self.key or not self.author or self.observed_at.utcoffset() is None:
            raise ValueError("Provide an ID, author and timezone-aware observation time")
        if self.source not in ("ordinary", "ranked"):
            raise ValueError("Unknown history source")
        if not all(isinstance(v, (int, np.integer)) and v >= 0 for v in (self.likes, self.views)):
            raise ValueError("Both counts must be nonnegative integers")


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"https?://\S+|@[A-Za-z0-9_]+", " ", text).strip()


def embedding_prompt(text: str) -> str:
    """Input to the frozen text encoder before tokenization."""
    return "title: none | text: " + _clean(text)


def judge_body(text: str) -> str:
    """Only this body and an arbitrary item key go to the rater."""
    masked = re.sub(r"https?://\S+|[@＠][A-Za-z0-9_]+", "□", text)
    return masked.replace("\n", "↵").replace("\r", "").replace("\t", " ")


def decode_scores(code: str) -> tuple[int, ...]:
    if not re.fullmatch(r"[1-9A]{8}", code):
        raise ValueError("Expected one digit per axis (1–9 or A for 10)")
    return tuple(int(value, 16) for value in code)


def _trigrams(text: str) -> set[str]:
    compact = re.sub(r"[^\wぁ-んァ-ン一-龠]", "", _clean(text).casefold())
    return {compact[i : i + 3] for i in range(len(compact) - 2)}


def context_columns(
    post: Post, *, history: Iterable[Observation] = (), panel: Iterable[Post] = ()
) -> NDArray[np.float64]:
    """Return 5 time, 3 media, 2 topic-overlap and 8 author-history features."""
    local = post.posted_at.astimezone(JST)
    h = (local.hour + local.minute / 60) * math.pi / 12
    w = local.weekday() * 2 * math.pi / 7
    clock = [math.sin(h), math.cos(h), math.sin(w), math.cos(w), local.weekday() >= 5]
    media = [post.kind == "image", post.kind == "video", min(post.attachments, 4)]

    author = post.author.lower()
    terms = _trigrams(post.text)
    start = local - timedelta(days=1)
    overlap = []
    panel_ids = set()
    for other in panel:
        if other.author.lower() == author or not start <= other.posted_at < local:
            continue
        if other.key == post.key or other.key in panel_ids:
            raise ValueError("Target or repeated ID in the reference panel")
        panel_ids.add(other.key)
        ref = _trigrams(other.text)
        overlap.append(len(terms & ref) / math.sqrt(max(1, len(terms) * len(ref))))
    trend = [max(overlap, default=0), sum(x > 0 for x in overlap) / max(1, len(overlap))]

    sources: dict[str, list[Observation]] = {"ordinary": [], "ranked": []}
    seen = set()
    for obs in history:
        if obs.author.lower() != author or obs.observed_at >= local:
            continue
        if obs.key == post.key or obs.key in seen:
            raise ValueError("Target or repeated ID in eligible history")
        seen.add(obs.key)
        sources[obs.source].append(obs)

    prior = []
    for source in ("ordinary", "ranked"):
        items = sources[source]
        prior.extend(
            [
                bool(items),
                len(items),
                math.log1p(median(r.likes for r in items)) if items else 0,
                math.log1p(median(r.views for r in items)) if items else 0,
            ]
        )
    return np.array(clock + media + trend + prior, dtype=np.float64)


def _unit(vector: ArrayLike) -> np.ndarray:
    # Retain float32 normalization when given float32 encoder output.
    arr = np.asarray(vector)
    if arr.shape != (768,) or arr.dtype.kind not in "fiu" or not np.isfinite(arr).all():
        raise ValueError("Expected 768 finite components")
    length = np.linalg.norm(arr)
    if not np.isfinite(length) or length == 0:
        raise ValueError("Expected a nonzero vector of finite length")
    return arr / length


def encode(
    post: Post,
    *,
    text_vector: ArrayLike,
    scores: ArrayLike,
    image_vector: ArrayLike | None = None,
    history: Iterable[Observation] = (),
    panel: Iterable[Post] = (),
) -> NDArray[np.float64]:
    """Assemble one 1,562-column row. Apply standardization after splitting."""
    judge = np.asarray(scores, dtype=np.float64)
    if judge.shape != (len(AXES),) or not np.isin(judge, np.arange(1, 11)).all():
        raise ValueError("Expected eight integer ratings between 1 and 10")
    if (post.kind == "image") != (image_vector is not None):
        raise ValueError("Only image posts require and accept a first-image vector")
    pixels = _unit(image_vector) if image_vector is not None else np.zeros(768)
    context = context_columns(post, history=history, panel=panel)
    return np.concatenate((_unit(text_vector), judge, context, pixels))
