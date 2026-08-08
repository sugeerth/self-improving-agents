"""The self-improvement loop: the graph learns from outcomes.

After each task run an evaluator scores the final output in [0, 1]. The
loop then does credit assignment over the run, in one of three modes:

- "ema": w += lr * (reward - w). Simple, bounded, converges toward the
  mean reward of runs through that edge.
- "advantage": REINFORCE-with-baseline *style* — a per-task-type baseline
  turns rewards into advantages, so better-than-average runs strengthen
  their edges even late in training when all rewards are high.
- "reinforce": the real thing. The softmax router records, per decision,
  which edges were on offer and the probabilities it assigned. The update
  is the exact log-likelihood policy gradient in logit space:

      grad log pi(chosen) = 1 - p(chosen)   for the chosen edge
      grad log pi(other)  = -p(other)       for every offered alternative

      logit(edge) += step * advantage * grad

  so unchosen alternatives are actively pushed down in proportion to the
  probability the policy wasted on them — the GPTSwarm edge-optimization
  rule, in stdlib form. Requires the softmax routing strategy.

Orthogonal learning refinements, applicable to any mode:

- credit_decay (gamma): positional discounting. The edge chosen at
  decision i of L gets its update scaled by gamma^(L-1-i): later
  decisions, closer to the observed reward, receive more credit.
- adaptive_lr: AdaGrad-style per-edge step sizes. Each edge accumulates
  squared gradients; step = lr / sqrt(G + 1). Frequently-updated edges
  settle; rarely-updated edges stay plastic.
- Beta posteriors: every run updates each used edge's per-task-type
  Beta(alpha, beta) posterior (alpha += r, beta += 1-r) — the evidence the
  Thompson-sampling router draws from.

Between epochs the loop performs structural updates:

- prune: edges tried enough times with consistently low weight are removed
  (AgentPrune-style topology sparsification)
- rewire: add an exploratory edge between unconnected agents. Two
  flavors: "random" (uniform) and "optimistic" — pick the absent edge
  whose destination agent has the best attributed-reward EMA, so structure
  search is guided by node performance rather than luck.
- evolve / remember: optional AgentEvolver and ExperienceStore hooks.

Diagnostics: every epoch reports normalized routing-policy entropy
(1.0 = uniform routing, 0.0 = deterministic), computed from the actual
decisions taken — watch exploration collapse as the graph converges.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, TYPE_CHECKING

from .agent import Task
from .graph import AgentGraph
from .runtime import GraphRuntime, RunTrace

if TYPE_CHECKING:
    from .evolution import AgentEvolver
    from .memory import ExperienceStore

Evaluator = Callable[[RunTrace], float]

WEIGHT_MIN, WEIGHT_MAX = 0.02, 1.0
LOGIT_CLAMP = 4.0  # keeps sigmoid weights within ~[0.018, 0.982]


def _clamp(w: float) -> float:
    return min(WEIGHT_MAX, max(WEIGHT_MIN, w))


def _logit(w: float) -> float:
    w = min(0.98, max(0.02, w))
    return math.log(w / (1.0 - w))


def _sigmoid(x: float) -> float:
    x = min(LOGIT_CLAMP, max(-LOGIT_CLAMP, x))
    return 1.0 / (1.0 + math.exp(-x))


@dataclass
class EpochStats:
    epoch: int
    mean_reward: float
    best_reward: float
    edges: int
    policy_entropy: float = 0.0
    pruned: list[tuple[str, str]] = field(default_factory=list)
    added: list[tuple[str, str]] = field(default_factory=list)
    events: list[str] = field(default_factory=list)


class SelfImprovementLoop:
    def __init__(
        self,
        runtime: GraphRuntime,
        evaluator: Evaluator,
        mode: str = "ema",
        learning_rate: float = 0.3,
        baseline_rate: float = 0.2,
        credit_decay: float = 1.0,
        adaptive_lr: bool = False,
        prune_threshold: float = 0.15,
        prune_min_visits: int = 5,
        rewire_probability: float = 0.15,
        rewire_strategy: str = "random",
        plasticity: float = 0.0,
        memory: "ExperienceStore | None" = None,
        evolver: "AgentEvolver | None" = None,
        seed: int | None = None,
    ):
        if mode not in ("ema", "advantage", "reinforce"):
            raise ValueError(
                f"unknown mode {mode!r}: use 'ema', 'advantage', or 'reinforce'"
            )
        if mode == "reinforce" and runtime.strategy != "softmax":
            raise ValueError(
                "mode='reinforce' needs the stochastic softmax policy; "
                f"runtime uses strategy={runtime.strategy!r}"
            )
        if rewire_strategy not in ("random", "optimistic"):
            raise ValueError(
                f"unknown rewire_strategy {rewire_strategy!r}: use 'random' or 'optimistic'"
            )
        if not 0.0 < credit_decay <= 1.0:
            raise ValueError("credit_decay must be in (0, 1]")
        self.runtime = runtime
        self.evaluator = evaluator
        self.mode = mode
        self.learning_rate = learning_rate
        self.baseline_rate = baseline_rate
        self.credit_decay = credit_decay
        self.adaptive_lr = adaptive_lr
        self.prune_threshold = prune_threshold
        self.prune_min_visits = prune_min_visits
        self.rewire_probability = rewire_probability
        self.rewire_strategy = rewire_strategy
        self.plasticity = plasticity
        self.memory = memory if memory is not None else runtime.memory
        self.evolver = evolver
        self.rng = random.Random(seed)
        self.baselines: dict[str, float] = {}
        self.node_reward: dict[str, float] = {}
        self.history: list[EpochStats] = []
        self.edge_history: list[dict[tuple[str, str], float]] = []

    # ---- credit assignment --------------------------------------------

    def _step(self, stats, gradient: float) -> float:
        """Step size for this update; AdaGrad-style if adaptive_lr."""
        if not self.adaptive_lr:
            return self.learning_rate * gradient
        stats.grad_sq += gradient * gradient
        return self.learning_rate * gradient / math.sqrt(stats.grad_sq + 1.0)

    def _positional_discounts(self, n: int) -> list[float]:
        return [self.credit_decay ** (n - 1 - i) for i in range(n)]

    def _reinforce_policy_gradient(self, trace: RunTrace, advantage: float) -> None:
        """Exact log-likelihood gradient over recorded softmax decisions."""
        graph = self.runtime.graph
        task_type = trace.task.task_type
        decisions = [d for d in trace.decisions if d.probs is not None]
        discounts = self._positional_discounts(len(decisions))
        for decision, discount in zip(decisions, discounts):
            for edge, prob in zip(decision.options, decision.probs):
                stats = graph.edges.get(edge)
                if stats is None:
                    continue
                indicator = 1.0 if edge == decision.chosen else 0.0
                gradient = advantage * discount * (indicator - prob)
                step = self._step(stats, gradient)
                stats.weight = _sigmoid(_logit(stats.weight) + step)
                current = stats.weight_for(task_type)
                stats.by_type[task_type] = _sigmoid(_logit(current) + step)

    def _value_update(self, trace: RunTrace, reward: float) -> None:
        """EMA / advantage updates along the edges actually used."""
        graph = self.runtime.graph
        task_type = trace.task.task_type
        edges = trace.edges_used
        discounts = self._positional_discounts(len(edges))
        baseline = self.baselines.get(task_type, 0.5)
        for edge, discount in zip(edges, discounts):
            stats = graph.edges.get(edge)
            if stats is None:
                continue
            if self.mode == "ema":
                gradient_g = discount * (reward - stats.weight)
                gradient_t = discount * (reward - stats.weight_for(task_type))
            else:  # advantage
                gradient_g = gradient_t = discount * (reward - baseline)
            stats.weight = _clamp(stats.weight + self._step(stats, gradient_g))
            stats.by_type[task_type] = _clamp(
                stats.weight_for(task_type) + self._step(stats, gradient_t)
            )

    def _reinforce(self, trace: RunTrace, reward: float) -> None:
        graph = self.runtime.graph
        task_type = trace.task.task_type

        # Bookkeeping shared by every mode: visit counts, reward totals,
        # the Beta posteriors that power Thompson routing, and the linear
        # models that power contextual routing.
        features = (
            self.runtime.task_features(trace.task)
            if self.runtime.strategy == "contextual"
            else None
        )
        for edge in trace.edges_used:
            stats = graph.edges.get(edge)
            if stats is None:
                continue
            stats.visits += 1
            stats.total_reward += reward
            stats.observe_bernoulli(task_type, reward)
            if features is not None:
                stats.contextual_model(self.runtime.context_dimensions).update(
                    features, reward
                )

        if self.mode == "reinforce":
            baseline = self.baselines.get(task_type, 0.5)
            self._reinforce_policy_gradient(trace, reward - baseline)
        else:
            self._value_update(trace, reward)

        if self.mode in ("advantage", "reinforce"):
            baseline = self.baselines.get(task_type, 0.5)
            self.baselines[task_type] = baseline + self.baseline_rate * (reward - baseline)

        # Node-attributed reward EMA (guides optimistic rewiring).
        for name in set(trace.path):
            prev = self.node_reward.get(name, reward)
            self.node_reward[name] = prev + 0.3 * (reward - prev)

    # ---- forgetting ----------------------------------------------------

    def _forget(self) -> None:
        """Plasticity: decay all learned state toward its prior so stale
        knowledge fades — weights toward 0.5, visit counts shrink (re-opens
        UCB's bonus), Beta posteriors flatten toward (1, 1), and AdaGrad
        accumulators shrink so steps can grow again."""
        if self.plasticity <= 0:
            return
        keep = 1.0 - self.plasticity
        for stats in self.runtime.graph.edges.values():
            stats.weight += self.plasticity * (0.5 - stats.weight)
            for task_type in stats.by_type:
                stats.by_type[task_type] += self.plasticity * (0.5 - stats.by_type[task_type])
            stats.visits = int(stats.visits * keep)
            stats.grad_sq *= keep
            for key, (alpha, beta) in list(stats.posterior.items()):
                stats.posterior[key] = [1.0 + (alpha - 1.0) * keep, 1.0 + (beta - 1.0) * keep]
            if stats.model is not None:
                stats.model.decay(keep)

    # ---- structural updates -------------------------------------------

    def _prune(self) -> list[tuple[str, str]]:
        """Remove edges the graph has learned are bad — but never one that
        severs the graph's ability to finish a run.

        The safety check is reachability, not degree. Keeping "at least one
        outgoing edge" per node is not sufficient: in a chain, the single
        link joining two halves passes that test, and removing it strands
        every run at max_hops. `severs_completion` asks the real question —
        can each entry agent still reach some terminal? — and that is what
        makes autonomous topology surgery safe.
        """
        graph = self.runtime.graph
        pruned = []
        for edge, stats in list(graph.edges.items()):
            if stats.visits < self.prune_min_visits or stats.weight >= self.prune_threshold:
                continue
            if len(graph.successors(edge[0])) <= 1:
                continue
            if graph.severs_completion(edge):
                continue   # cut edge: pruning it would strand runs
            graph.remove_edge(*edge)
            pruned.append(edge)
        return pruned

    def _rewire_candidates(self) -> list[tuple[str, str]]:
        graph = self.runtime.graph
        names = list(graph.agents)
        return [
            (src, dst)
            for src in names
            for dst in names
            if src != dst
            and (src, dst) not in graph.edges
            and not graph.agents[src].is_terminal   # terminals end runs
            and not graph.agents[dst].is_entry      # nothing routes back to entry
        ]

    def _rewire(self) -> list[tuple[str, str]]:
        if self.rng.random() >= self.rewire_probability:
            return []
        candidates = self._rewire_candidates()
        if not candidates:
            return []
        if self.rewire_strategy == "optimistic":
            # Structure search guided by node performance: wire toward the
            # agent with the best attributed reward (jitter breaks ties).
            src, dst = max(
                candidates,
                key=lambda edge: self.node_reward.get(edge[1], 0.5)
                + self.rng.uniform(0, 1e-6),
            )
        else:
            src, dst = self.rng.choice(candidates)
        self.runtime.graph.add_edge(src, dst, weight=0.4)  # slightly optimistic prior
        return [(src, dst)]

    # ---- diagnostics ---------------------------------------------------

    @staticmethod
    def _policy_entropy(traces: list[RunTrace]) -> float:
        """Mean normalized entropy of routing choices, grouped by source
        node. 1.0 = uniform over options, 0.0 = fully deterministic."""
        chosen_by_src: dict[str, Counter] = defaultdict(Counter)
        max_options: dict[str, int] = defaultdict(lambda: 1)
        for trace in traces:
            for decision in trace.decisions:
                src = decision.chosen[0]
                chosen_by_src[src][decision.chosen[1]] += 1
                max_options[src] = max(max_options[src], len(decision.options))
        entropies = []
        for src, counts in chosen_by_src.items():
            if max_options[src] < 2:
                continue
            total = sum(counts.values())
            h = -sum(
                (c / total) * math.log(c / total) for c in counts.values() if c > 0
            )
            entropies.append(h / math.log(max_options[src]))
        return sum(entropies) / len(entropies) if entropies else 0.0

    # ---- the loop ------------------------------------------------------

    def run_epoch(self, tasks: list[Task], epoch: int = 0) -> EpochStats:
        rewards = []
        traces = []
        for task in tasks:
            trace = self.runtime.run(task)
            reward = self.evaluator(trace)
            trace.reward = reward
            rewards.append(reward)
            traces.append(trace)
            self._reinforce(trace, reward)
            if self.memory is not None:
                self.memory.record(trace)
            if self.evolver is not None:
                self.evolver.observe(trace, reward, self.runtime.graph)

        self._forget()
        pruned = self._prune()
        added = self._rewire()
        events = self.evolver.evolve(self.runtime.graph) if self.evolver else []
        self.edge_history.append(
            {edge: s.weight for edge, s in self.runtime.graph.edges.items()}
        )
        stats = EpochStats(
            epoch=epoch,
            mean_reward=sum(rewards) / len(rewards) if rewards else 0.0,
            best_reward=max(rewards) if rewards else 0.0,
            edges=len(self.runtime.graph.edges),
            policy_entropy=self._policy_entropy(traces),
            pruned=pruned,
            added=added,
            events=events,
        )
        self.history.append(stats)
        return stats

    def train(
        self,
        tasks: list[Task],
        epochs: int = 10,
        verbose: bool = True,
        anneal_to: float | None = None,
    ) -> list[EpochStats]:
        """Run the improvement loop for several epochs.

        If `anneal_to` is set, the routing temperature is annealed linearly
        from its starting value down to `anneal_to` — explore early, exploit
        the learned topology late. (Softmax routing only; UCB and Thompson
        carry their own exploration.)
        """
        start_temp = self.runtime.temperature
        for epoch in range(epochs):
            if anneal_to is not None and epochs > 1:
                frac = epoch / (epochs - 1)
                self.runtime.temperature = start_temp + frac * (anneal_to - start_temp)
            stats = self.run_epoch(tasks, epoch=epoch)
            if verbose:
                extras = []
                if stats.pruned:
                    extras.append(f"pruned {stats.pruned}")
                if stats.added:
                    extras.append(f"added {stats.added}")
                extras.extend(stats.events)
                suffix = ("  |  " + "; ".join(extras)) if extras else ""
                print(
                    f"epoch {epoch:>2}  mean reward {stats.mean_reward:.3f}  "
                    f"best {stats.best_reward:.3f}  entropy {stats.policy_entropy:.2f}  "
                    f"edges {stats.edges}{suffix}"
                )
        return self.history
