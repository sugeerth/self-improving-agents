"""LinUCB: per-edge linear reward models with uncertainty.

The other routers learn one number per edge per task type. This one learns
a *function* of the task: each edge fits a ridge-regression model
`reward ~ theta . x` over the task's feature vector, and routes by

    score = theta . x  +  alpha * sqrt(x^T A^-1 x)

— predicted reward plus a confidence radius that shrinks in the directions
the edge has already seen evidence for. That is LinUCB (Li et al. 2010),
and it buys the thing per-task-type tables cannot: **generalization to
tasks the graph has never been given a label for**, because a new task
that shares words with successful past tasks lands near them in feature
space.

Implementation notes:

- `A^-1` is maintained directly by Sherman-Morrison rank-1 updates, so no
  matrix inversion is ever performed: A' = A + x x^T implies
  A'^-1 = A^-1 - (A^-1 x)(A^-1 x)^T / (1 + x^T A^-1 x).
- Feature vectors are sparse dicts, so prediction is O(nnz) and updates
  are O(d^2) with d small (32 by default).
- Pure stdlib; no numpy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def invert(matrix: list[list[float]]) -> list[list[float]]:
    """Gauss-Jordan inverse with partial pivoting.

    Only needed by `decay`; the hot path never inverts anything.
    """
    n = len(matrix)
    work = [
        row[:] + [1.0 if i == j else 0.0 for j in range(n)]
        for i, row in enumerate(matrix)
    ]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(work[r][col]))
        work[col], work[pivot] = work[pivot], work[col]
        divisor = work[col][col]
        if abs(divisor) < 1e-15:
            continue
        work[col] = [v / divisor for v in work[col]]
        for row in range(n):
            if row != col and work[row][col] != 0.0:
                factor = work[row][col]
                work[row] = [v - factor * w for v, w in zip(work[row], work[col])]
    return [row[n:] for row in work]


@dataclass
class LinUCBModel:
    """Ridge-regression reward model with a UCB exploration bonus.

    Keeps both the precision matrix `A` and its inverse. `A` is what
    "accumulated evidence" actually means, so decaying evidence is only
    well-defined there: shrinking `A^-1` toward the prior *grows* it and
    partly cancels the shrinking of `b`, which made a decayed model
    predict more confidently than before it forgot.
    """

    dimensions: int
    ridge: float = 1.0
    _a: list[list[float]] = field(default_factory=list, repr=False)
    _a_inv: list[list[float]] = field(default_factory=list, repr=False)
    _b: list[float] = field(default_factory=list, repr=False)
    updates: int = 0

    def __post_init__(self) -> None:
        if not self._a:
            self._a = [
                [self.ridge if i == j else 0.0 for j in range(self.dimensions)]
                for i in range(self.dimensions)
            ]
        if not self._a_inv:
            scale = 1.0 / self.ridge
            self._a_inv = [
                [scale if i == j else 0.0 for j in range(self.dimensions)]
                for i in range(self.dimensions)
            ]
        if not self._b:
            self._b = [0.0] * self.dimensions

    # ---- inference -----------------------------------------------------

    def theta(self) -> list[float]:
        """Ridge solution theta = A^-1 b."""
        return [
            sum(self._a_inv[i][j] * self._b[j] for j in range(self.dimensions))
            for i in range(self.dimensions)
        ]

    def predict(self, x: dict[int, float]) -> float:
        theta = self.theta()
        return sum(theta[i] * v for i, v in x.items())

    def uncertainty(self, x: dict[int, float]) -> float:
        """sqrt(x^T A^-1 x) — the confidence radius along this task."""
        total = 0.0
        for i, xi in x.items():
            row = self._a_inv[i]
            total += xi * sum(row[j] * xj for j, xj in x.items())
        return math.sqrt(max(0.0, total))

    def score(self, x: dict[int, float], alpha: float) -> float:
        return self.predict(x) + alpha * self.uncertainty(x)

    # ---- learning ------------------------------------------------------

    def update(self, x: dict[int, float], reward: float) -> None:
        """Sherman-Morrison rank-1 update; no inversion."""
        # A^-1 x  (dense, only columns present in x contribute)
        a_inv_x = [
            sum(self._a_inv[i][j] * xj for j, xj in x.items())
            for i in range(self.dimensions)
        ]
        denominator = 1.0 + sum(xi * a_inv_x[i] for i, xi in x.items())
        if denominator <= 1e-12:
            return
        for i in range(self.dimensions):
            scale = a_inv_x[i] / denominator
            if scale == 0.0:
                continue
            row = self._a_inv[i]
            for j in range(self.dimensions):
                row[j] -= scale * a_inv_x[j]
        for i, xi in x.items():
            self._b[i] += reward * xi
            row = self._a[i]             # A += x x^T (sparse)
            for j, xj in x.items():
                row[j] += xi * xj
        self.updates += 1

    def decay(self, factor: float) -> None:
        """Shrink accumulated evidence toward the prior.

        Done in precision space — A' = ridge*I + factor*(A - ridge*I),
        b' = factor*b — then the inverse is recomputed. Decay runs once per
        epoch at most, so the O(d^3) inversion is irrelevant next to the
        O(d^2) updates it sits beside.
        """
        if not 0.0 < factor <= 1.0:
            return
        for i in range(self.dimensions):
            self._b[i] *= factor
            row = self._a[i]
            for j in range(self.dimensions):
                prior = self.ridge if i == j else 0.0
                row[j] = prior + (row[j] - prior) * factor
        self._a_inv = invert(self._a)

    # ---- persistence ---------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "dimensions": self.dimensions,
            "ridge": self.ridge,
            "a": [list(row) for row in self._a],
            "a_inv": [list(row) for row in self._a_inv],
            "b": list(self._b),
            "updates": self.updates,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LinUCBModel":
        a = [list(row) for row in data["a"]] if "a" in data else []
        a_inv = [list(row) for row in data["a_inv"]]
        model = cls(
            dimensions=data["dimensions"],
            ridge=data.get("ridge", 1.0),
            _a=a or [],
            _a_inv=a_inv,
            _b=list(data["b"]),
        )
        if not a:   # state saved before A was tracked: recover it
            model._a = invert(a_inv)
        model.updates = data.get("updates", 0)
        return model
