"""Off-policy evaluation: score a routing policy you have not run.

Changing a router is expensive — you have to run it, and on a real agent
graph every run costs model calls. But the softmax router already records
the probability it assigned to each choice, and that propensity is exactly
what is needed to estimate a *different* policy's value from logs you
already have.

Three standard estimators, in increasing sophistication:

- IPS (inverse propensity scoring): reweight each logged reward by
  pi_target(a|x) / pi_logging(a|x). Unbiased, but high variance when the
  target policy concentrates on rarely-logged actions.
- SNIPS (self-normalized IPS): divide by the sum of weights instead of the
  count. Slightly biased, far lower variance, and it cannot report a value
  outside the range of observed rewards — usually the one to trust.
- Doubly robust: combine a reward model with IPS correction, so the
  estimate is right if *either* the reward model or the propensities are.

Validity requires **support**: the logging policy must have given every
action the target policy likes a non-zero chance. A greedy logging policy
teaches you nothing about alternatives, which is itself a good argument
for keeping some exploration on in production.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from .algorithms import softmax
from .graph import AgentGraph
from .runtime import RunTrace

Edge = tuple[str, str]
# context key -> {edge: probability}
PolicyProbs = Callable[[str, list[Edge]], dict[Edge, float]]


@dataclass
class LoggedDecision:
    """One decision, with the probability the logging policy gave it."""

    context: str
    options: list[Edge]
    chosen: Edge
    propensity: float
    reward: float


@dataclass
class DecisionLog:
    """Logged decisions suitable for off-policy evaluation."""

    decisions: list[LoggedDecision] = field(default_factory=list)

    def record_trace(self, trace: RunTrace, first_decision_only: bool = True) -> None:
        """Log a trace's routing decisions.

        Defaults to the first decision per run. That keeps the estimand
        exactly a contextual-bandit one (single action, single reward). The
        trace reward is not decomposable across hops, so logging every
        decision would attribute the whole outcome to each — fine as a
        heuristic, wrong as an estimator, hence the default.
        """
        if trace.reward is None:
            return
        for decision in trace.decisions:
            if decision.probs is None:
                continue
            index = decision.options.index(decision.chosen)
            self.decisions.append(LoggedDecision(
                context=trace.task.task_type,
                options=list(decision.options),
                chosen=decision.chosen,
                propensity=max(1e-9, decision.probs[index]),
                reward=trace.reward,
            ))
            if first_decision_only:
                break

    def __len__(self) -> int:
        return len(self.decisions)


def softmax_policy(
    graph: AgentGraph, temperature: float, pagerank_bias: float = 0.0
) -> PolicyProbs:
    """The policy 'route with this graph's weights at this temperature'.

    Use it as an evaluation target: what would we get if we annealed the
    temperature down, or adopted a graph trained elsewhere?
    """
    def probs(context: str, options: list[Edge]) -> dict[Edge, float]:
        pr = graph.pagerank(context) if pagerank_bias else {}
        scores = [
            graph.edges[edge].weight_for(context)
            * (1.0 + pagerank_bias * pr.get(edge[1], 0.0))
            if edge in graph.edges else 0.0
            for edge in options
        ]
        return dict(zip(options, softmax(scores, temperature)))

    return probs


def _weights(log: DecisionLog, target: PolicyProbs) -> list[tuple[float, float]]:
    pairs = []
    for decision in log.decisions:
        target_probs = target(decision.context, decision.options)
        weight = target_probs.get(decision.chosen, 0.0) / decision.propensity
        pairs.append((weight, decision.reward))
    return pairs


def ips(log: DecisionLog, target: PolicyProbs) -> float:
    """Inverse propensity scoring — unbiased, higher variance."""
    pairs = _weights(log, target)
    if not pairs:
        return 0.0
    return sum(w * r for w, r in pairs) / len(pairs)


def snips(log: DecisionLog, target: PolicyProbs) -> float:
    """Self-normalized IPS — the low-variance default."""
    pairs = _weights(log, target)
    total_weight = sum(w for w, _r in pairs)
    if total_weight <= 0:
        return 0.0
    return sum(w * r for w, r in pairs) / total_weight


def doubly_robust(
    log: DecisionLog,
    target: PolicyProbs,
    reward_model: Callable[[str, Edge], float] | None = None,
) -> float:
    """Doubly robust: correct if either the reward model or propensities are.

    With no `reward_model`, one is fitted from the log itself as the mean
    reward per (context, edge) — a direct-method baseline that the IPS term
    then corrects.
    """
    if reward_model is None:
        sums: dict[tuple[str, Edge], list[float]] = {}
        for d in log.decisions:
            bucket = sums.setdefault((d.context, d.chosen), [0.0, 0.0])
            bucket[0] += d.reward
            bucket[1] += 1.0
        overall = (
            sum(d.reward for d in log.decisions) / len(log.decisions)
            if log.decisions else 0.0
        )

        def reward_model(context: str, edge: Edge) -> float:  # type: ignore[misc]
            bucket = sums.get((context, edge))
            return bucket[0] / bucket[1] if bucket and bucket[1] else overall

    if not log.decisions:
        return 0.0

    total = 0.0
    for d in log.decisions:
        target_probs = target(d.context, d.options)
        direct = sum(
            target_probs.get(edge, 0.0) * reward_model(d.context, edge)
            for edge in d.options
        )
        weight = target_probs.get(d.chosen, 0.0) / d.propensity
        total += direct + weight * (d.reward - reward_model(d.context, d.chosen))
    return total / len(log.decisions)


def effective_sample_size(log: DecisionLog, target: PolicyProbs) -> float:
    """Kish ESS of the importance weights — how much data really counts.

    An ESS far below len(log) means the estimate rests on a handful of
    lucky logged decisions and should not be trusted, however tight it
    looks. This is the diagnostic that stops off-policy evaluation from
    quietly lying to you.
    """
    weights = [w for w, _r in _weights(log, target)]
    total = sum(weights)
    squared = sum(w * w for w in weights)
    if squared <= 0:
        return 0.0
    return (total * total) / squared
