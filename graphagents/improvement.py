"""The self-improvement loop: the graph learns from outcomes.

After each task run an evaluator scores the final output in [0, 1]. Every
edge used on the run's path is updated. Two credit-assignment modes:

- "ema": w += lr * (reward - w). Simple, bounded, always converges toward
  the mean reward of runs through that edge.
- "advantage": REINFORCE-with-baseline style. A per-task-type baseline
  tracks the running mean reward; edges are pushed by the *advantage*
  (reward - baseline), so better-than-average runs strengthen their edges
  and worse-than-average runs weaken them — even late in training when all
  rewards are high. This is the closest stdlib analog of GPTSwarm's
  REINFORCE edge optimization.

Between epochs the loop performs structural updates:

- prune: edges tried enough times with consistently low weight are removed
  (AgentPrune-style topology sparsification)
- rewire: occasionally add an exploratory edge between unconnected agents
  (G-Designer-style topology search, minus the GNN)
- evolve: optionally, an AgentEvolver mutates underperforming agents and
  clones bottleneck agents (node-level optimization)
- record: optionally, every trace lands in an ExperienceStore the runtime
  can replay from (memory-backed exploitation)
"""

from __future__ import annotations

import random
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


def _clamp(w: float) -> float:
    return min(WEIGHT_MAX, max(WEIGHT_MIN, w))


@dataclass
class EpochStats:
    epoch: int
    mean_reward: float
    best_reward: float
    edges: int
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
        prune_threshold: float = 0.15,
        prune_min_visits: int = 5,
        rewire_probability: float = 0.15,
        plasticity: float = 0.0,
        memory: "ExperienceStore | None" = None,
        evolver: "AgentEvolver | None" = None,
        seed: int | None = None,
    ):
        if mode not in ("ema", "advantage"):
            raise ValueError(f"unknown mode {mode!r}: use 'ema' or 'advantage'")
        self.runtime = runtime
        self.evaluator = evaluator
        self.mode = mode
        self.learning_rate = learning_rate
        self.baseline_rate = baseline_rate
        self.prune_threshold = prune_threshold
        self.prune_min_visits = prune_min_visits
        self.rewire_probability = rewire_probability
        self.plasticity = plasticity
        self.memory = memory if memory is not None else runtime.memory
        self.evolver = evolver
        self.rng = random.Random(seed)
        self.baselines: dict[str, float] = {}
        self.history: list[EpochStats] = []
        self.edge_history: list[dict[tuple[str, str], float]] = []

    # ---- credit assignment --------------------------------------------

    def _delta(self, current: float, reward: float, task_type: str) -> float:
        if self.mode == "ema":
            return self.learning_rate * (reward - current)
        baseline = self.baselines.get(task_type, 0.5)
        return self.learning_rate * (reward - baseline)

    def _reinforce(self, trace: RunTrace, reward: float) -> None:
        graph = self.runtime.graph
        task_type = trace.task.task_type
        for edge in trace.edges_used:
            stats = graph.edges.get(edge)
            if stats is None:
                continue
            stats.visits += 1
            stats.total_reward += reward
            stats.weight = _clamp(
                stats.weight + self._delta(stats.weight, reward, task_type)
            )
            current = stats.weight_for(task_type)
            stats.by_type[task_type] = _clamp(
                current + self._delta(current, reward, task_type)
            )
        if self.mode == "advantage":
            baseline = self.baselines.get(task_type, 0.5)
            self.baselines[task_type] = baseline + self.baseline_rate * (reward - baseline)

    def _forget(self) -> None:
        """Plasticity: decay weights toward the neutral prior and shrink
        visit counts, so stale knowledge fades and the graph can re-adapt
        when the world drifts (agents change, tasks shift).

        Under UCB routing, shrinking `visits` re-opens the exploration bonus
        for edges that were long since written off.
        """
        if self.plasticity <= 0:
            return
        for stats in self.runtime.graph.edges.values():
            stats.weight += self.plasticity * (0.5 - stats.weight)
            for task_type in stats.by_type:
                stats.by_type[task_type] += self.plasticity * (0.5 - stats.by_type[task_type])
            stats.visits = int(stats.visits * (1.0 - self.plasticity))

    # ---- structural updates -------------------------------------------

    def _prune(self) -> list[tuple[str, str]]:
        graph = self.runtime.graph
        pruned = []
        for edge, stats in list(graph.edges.items()):
            if stats.visits >= self.prune_min_visits and stats.weight < self.prune_threshold:
                # Never disconnect an agent's only outgoing edge.
                if len(graph.successors(edge[0])) > 1:
                    graph.remove_edge(*edge)
                    pruned.append(edge)
        return pruned

    def _rewire(self) -> list[tuple[str, str]]:
        graph = self.runtime.graph
        added = []
        if self.rng.random() >= self.rewire_probability:
            return added
        names = list(graph.agents)
        candidates = [
            (src, dst)
            for src in names
            for dst in names
            if src != dst
            and (src, dst) not in graph.edges
            and not graph.agents[src].is_terminal   # terminals end runs
            and not graph.agents[dst].is_entry      # nothing routes back to entry
        ]
        if candidates:
            src, dst = self.rng.choice(candidates)
            graph.add_edge(src, dst, weight=0.4)   # slightly optimistic prior
            added.append((src, dst))
        return added

    # ---- the loop ------------------------------------------------------

    def run_epoch(self, tasks: list[Task], epoch: int = 0) -> EpochStats:
        rewards = []
        for task in tasks:
            trace = self.runtime.run(task)
            reward = self.evaluator(trace)
            trace.reward = reward
            rewards.append(reward)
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
        the learned topology late.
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
                    f"best {stats.best_reward:.3f}  edges {stats.edges}{suffix}"
                )
        return self.history
