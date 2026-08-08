"""Turning a task into a feature vector, with no dependencies.

Everything else in this framework routes on `task.task_type` — a discrete
label a human attaches to the task. That is a strong assumption: it means
the system can never route a task whose label it has not seen before.

This module drops that assumption by featurizing the task *text*, so
routing can generalize from "implement a rate limiter" to a task nobody
labelled, purely from the words it shares with tasks that went well.

The vectorizer is deliberately humble: hashed unigrams and bigrams,
L2-normalized. It is bag-of-words similarity, not semantic understanding
— a task worded entirely differently from anything seen before will not
generalize, and the tests say so. Swap in real embeddings by passing any
callable that returns a sparse dict.
"""

from __future__ import annotations

import hashlib
import math
import re

from .agent import Task

DEFAULT_DIMENSIONS = 32
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens plus adjacent bigrams."""
    words = _TOKEN.findall(text.lower())
    bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]
    return words + bigrams


def _bucket(token: str, dimensions: int) -> int:
    digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dimensions


def hash_features(
    text: str,
    dimensions: int = DEFAULT_DIMENSIONS,
    extra: str | None = None,
) -> dict[int, float]:
    """Hash text into a sparse, L2-normalized feature dict.

    `extra` (typically the task type, when one is known) is hashed as an
    additional token, so an explicit label still helps when present but is
    never required. A bias feature occupies bucket 0's neighbour so that
    an empty task still produces a usable vector.
    """
    counts: dict[int, float] = {}
    tokens = tokenize(text)
    if extra:
        tokens.append(f"__type__{extra}")
    for token in tokens:
        index = _bucket(token, dimensions)
        counts[index] = counts.get(index, 0.0) + 1.0

    norm = math.sqrt(sum(v * v for v in counts.values()))
    if norm == 0.0:
        return {0: 1.0}   # bias-only vector for an empty task
    return {i: v / norm for i, v in counts.items()}


def task_features(
    task: Task,
    dimensions: int = DEFAULT_DIMENSIONS,
    use_task_type: bool = True,
) -> dict[int, float]:
    """Feature vector for a task: its prompt, optionally plus its label."""
    return hash_features(
        task.prompt,
        dimensions=dimensions,
        extra=task.task_type if use_task_type else None,
    )
