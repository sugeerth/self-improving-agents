"""Small statistics toolkit, so claims come with error bars.

Written after an audit in this repo produced a clean, confident, and
completely spurious result ("PageRank bias hurts, -4.3 points") that
vanished under a wider sweep. The lesson was not "be more careful" but
"make the uncertainty impossible to omit", which is what these do.

Everything is stdlib and deterministic (seeded resampling).
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass


@dataclass
class Interval:
    """A point estimate with a confidence interval."""

    point: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0.0 or self.high < 0.0

    def __str__(self) -> str:
        return f"{self.point:.3f} [{self.low:.3f}, {self.high:.3f}]"


def bootstrap_mean(
    samples: list[float],
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap CI for the mean."""
    if not samples:
        return Interval(0.0, 0.0, 0.0)
    if len(samples) == 1:
        return Interval(samples[0], samples[0], samples[0])
    rng = random.Random(seed)
    n = len(samples)
    means = []
    for _ in range(resamples):
        means.append(sum(samples[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    tail = (1.0 - confidence) / 2.0
    return Interval(
        point=statistics.mean(samples),
        low=means[int(tail * resamples)],
        high=means[min(resamples - 1, int((1.0 - tail) * resamples))],
    )


def paired_difference(
    a: list[float],
    b: list[float],
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Bootstrap CI for the mean of (a - b), paired by index.

    Pairing matters: comparing two policies on the *same seeds* removes
    world-to-world variance, which is usually far larger than the effect
    being measured. An unpaired comparison of the same data will often
    show nothing at all.
    """
    if len(a) != len(b):
        raise ValueError("paired_difference needs equal-length samples")
    return bootstrap_mean(
        [x - y for x, y in zip(a, b)], resamples=resamples,
        confidence=confidence, seed=seed,
    )


def verdict(interval: Interval, label_better: str = "better", label_worse: str = "worse") -> str:
    """Plain-language reading of a difference interval."""
    if not interval.excludes_zero:
        return "no detectable difference"
    return label_better if interval.point > 0 else label_worse


def cohens_d(a: list[float], b: list[float]) -> float:
    """Standardized effect size — how big the difference is, not just whether."""
    if len(a) < 2 or len(b) < 2:
        return 0.0
    va, vb = statistics.variance(a), statistics.variance(b)
    pooled = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    if pooled == 0:
        return 0.0
    return (statistics.mean(a) - statistics.mean(b)) / pooled
