"""The self-improvement loop: the graph learns from outcomes.

After each task run an evaluator scores the final output in [0, 1]. Every
edge used on the run's path is updated toward that reward with an
exponential-moving-average rule (a lightweight stand-in for GPTSwarm's
REINFORCE edge optimization):

    w_new = w_old + lr * (reward - w_old)

Between epochs the loop performs structural updates:

- prune: edges that have been tried enough times and consistently earn low
  reward are removed (AgentPrune-style topology sparsification)
- rewire: with small probability, add an exploratory edge between agents
  that are not yet connected, so good routes that don't exist yet can be
  discovered (G-Designer-style topology search, minus the GNN)
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from .agent import Task
from .graph import AgentGraph
from .runtime import GraphRuntime, RunTrace

Evaluator = Callable[[RunTrace], float]


@dataclass
class EpochStats:
    epoch: int
    mean_reward: float
    best_reward: float
    edges: int
    pruned: list[tuple[str, str]] = field(default_factory=list)
    added: list[tuple[str, str]] = field(default_factory=list)


class SelfImprovementLoop:
    def __init__(
        self,
        runtime: GraphRuntime,
        evaluator: Evaluator,
        learning_rate: float = 0.3,
        prune_threshold: float = 0.15,
        prune_min_visits: int = 5,
        rewire_probability: float = 0.15,
        seed: int | None = None,
    ):
        self.runtime = runtime
        self.evaluator = evaluator
        self.learning_rate = learning_rate
        self.prune_threshold = prune_threshold
        self.prune_min_visits = prune_min_visits
        self.rewire_probability = rewire_probability
        self.rng = random.Random(seed)
        self.history: list[EpochStats] = []

    # ---- credit assignment --------------------------------------------

    def _reinforce(self, trace: RunTrace, reward: float) -> None:
        graph = self.runtime.graph
        task_type = trace.task.task_type
        for edge in trace.edges_used:
            stats = graph.edges.get(edge)
            if stats is None:
                continue
            stats.visits += 1
            stats.total_reward += reward
            stats.weight += self.learning_rate * (reward - stats.weight)
            current = stats.weight_for(task_type)
            stats.by_type[task_type] = current + self.learning_rate * (reward - current)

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

        pruned = self._prune()
        added = self._rewire()
        stats = EpochStats(
            epoch=epoch,
            mean_reward=sum(rewards) / len(rewards) if rewards else 0.0,
            best_reward=max(rewards) if rewards else 0.0,
            edges=len(self.runtime.graph.edges),
            pruned=pruned,
            added=added,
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
                suffix = ("  |  " + "; ".join(extras)) if extras else ""
                print(
                    f"epoch {epoch:>2}  mean reward {stats.mean_reward:.3f}  "
                    f"best {stats.best_reward:.3f}  edges {stats.edges}{suffix}"
                )
        return self.history
