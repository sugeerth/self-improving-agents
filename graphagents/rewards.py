"""Reward shaping helpers.

Evaluators map a RunTrace to a scalar reward in [0, 1]. These combinators
wrap a base quality evaluator with practical objectives:

- cost_penalized: quality minus a cost term. This is the AgentPrune
  objective made explicit — the graph learns routes that are not just good
  but *cheap*, dropping redundant expensive hops.
- length_penalized: mildly prefer shorter paths, all else equal.
"""

from __future__ import annotations

from typing import Callable

from .runtime import RunTrace

Evaluator = Callable[[RunTrace], float]


def _clip(value: float) -> float:
    return max(0.0, min(1.0, value))


def cost_penalized(base: Evaluator, weight: float = 0.05) -> Evaluator:
    """reward = quality − weight · total_cost, clipped to [0, 1].

    `trace.cost` is the sum of `cost_per_call` over every agent invocation
    on the run (see GraphRuntime). Pick `weight` so the cheapest acceptable
    route and the most expensive route differ by a meaningful margin.
    """

    def evaluate(trace: RunTrace) -> float:
        return _clip(base(trace) - weight * trace.cost)

    return evaluate


def length_penalized(base: Evaluator, weight: float = 0.02) -> Evaluator:
    """reward = quality − weight · hops, clipped to [0, 1]."""

    def evaluate(trace: RunTrace) -> float:
        return _clip(base(trace) - weight * max(0, len(trace.path) - 1))

    return evaluate
