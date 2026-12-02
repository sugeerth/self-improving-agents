"""Node-level self-improvement: evolve the agents, not just the edges.

Edge learning answers "who should talk to whom". Evolution answers "can the
agents themselves get better". Two mechanisms:

- mutate-and-select: the worst-performing agent (by reward EMA attributed to
  runs it participated in) gets its backend mutated; the mutation is kept if
  the agent's attributed reward improves over the next epoch, else reverted.
  Backends opt in by implementing `mutate(rng) -> undo` and `revert(undo)`.
- cloning: when one agent dominates PageRank (everything routes through it),
  clone it — same role, prompt, and a copy of its backend — and wire the
  clone with the original's edges. Redundancy for bottleneck agents.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .agent import Agent
from .graph import AgentGraph
from .runtime import RunTrace


@dataclass
class _Trial:
    agent: str
    undo: object
    ema_before: float


class AgentEvolver:
    def __init__(
        self,
        mutation_rate: float = 0.5,
        min_observations: int = 4,
        ema_rate: float = 0.3,
        keep_margin: float = 0.01,
        clone_dominance: float = 1.6,
        max_agents: int = 16,
        seed: int | None = None,
    ):
        self.mutation_rate = mutation_rate
        self.min_observations = min_observations
        self.ema_rate = ema_rate
        self.keep_margin = keep_margin
        self.clone_dominance = clone_dominance
        self.max_agents = max_agents
        self.rng = random.Random(seed)
        self.reward_ema: dict[str, float] = {}
        self.observations: dict[str, int] = {}
        self._trial: _Trial | None = None

    # ---- credit tracking ----------------------------------------------

    def observe(self, trace: RunTrace, reward: float, graph: AgentGraph) -> None:
        for name in set(trace.path):
            agent = graph.agents.get(name)
            if agent is None or agent.is_entry or agent.is_terminal:
                continue
            prev = self.reward_ema.get(name, reward)
            self.reward_ema[name] = prev + self.ema_rate * (reward - prev)
            self.observations[name] = self.observations.get(name, 0) + 1

    # ---- evolution steps ----------------------------------------------

    def _resolve_trial(self) -> list[str]:
        trial, self._trial = self._trial, None
        if trial is None:
            return []
        after = self.reward_ema.get(trial.agent, trial.ema_before)
        if after >= trial.ema_before + self.keep_margin:
            return [f"kept mutation on {trial.agent} ({trial.ema_before:.2f} -> {after:.2f})"]
        backend = self._backend_of(trial.agent)
        if backend is not None and hasattr(backend, "revert"):
            backend.revert(trial.undo)
        return [f"reverted mutation on {trial.agent} ({trial.ema_before:.2f} -> {after:.2f})"]

    def _backend_of(self, name: str):
        agent = self._graph.agents.get(name) if hasattr(self, "_graph") else None
        return agent.backend if agent else None

    def _start_trial(self, graph: AgentGraph) -> list[str]:
        if self.rng.random() >= self.mutation_rate:
            return []
        candidates = [
            name
            for name, agent in graph.agents.items()
            if not agent.is_entry
            and not agent.is_terminal
            and hasattr(agent.backend, "mutate")
            and self.observations.get(name, 0) >= self.min_observations
        ]
        if not candidates:
            return []
        worst = min(candidates, key=lambda n: self.reward_ema.get(n, 0.0))
        undo = graph.agents[worst].backend.mutate(self.rng)  # type: ignore[attr-defined]
        self._trial = _Trial(worst, undo, self.reward_ema.get(worst, 0.0))
        return [f"mutating {worst} (ema {self._trial.ema_before:.2f})"]

    def _maybe_clone(self, graph: AgentGraph) -> list[str]:
        """Duplicate the graph's worst structural chokepoint.

        Measured with *betweenness*, not PageRank. The distinction is the
        whole point: PageRank finds the agent the most traffic ends up at
        (often a terminal — cloning it relieves nothing), while betweenness
        finds the agent that the most shortest paths must pass *through*.
        That agent is the bottleneck, and a second copy of it is what
        actually widens the graph.
        """
        if len(graph.agents) >= self.max_agents:
            return []
        centrality = graph.bottlenecks()   # entry -> terminal flow only
        workers = {
            name: score
            for name, score in centrality.items()
            if not graph.agents[name].is_entry and not graph.agents[name].is_terminal
        }
        if not workers or max(workers.values()) <= 0:
            return []

        # Duplicating a chokepoint that performs badly just buys a second
        # copy of a liability — widening the road to nowhere. Once there is
        # enough evidence to rank agents, only consider bottlenecks that are
        # pulling their weight (at or above median attributed reward).
        rated = {n: self.reward_ema[n] for n in workers if n in self.reward_ema}
        if len(rated) >= 2:
            median = sorted(rated.values())[len(rated) // 2]
            qualified = {n: s for n, s in workers.items() if rated.get(n, median) >= median}
            workers = qualified or workers
        # Dominance = this agent's share of all path-flow, divided by the
        # share it would hold if flow were spread evenly. 1.0 means a
        # perfectly balanced graph (nobody is a bottleneck); >1 means one
        # agent is absorbing disproportionately many shortest paths. Using
        # the raw share instead would flag every worker in a small graph.
        total = sum(workers.values())
        top = max(workers, key=workers.get)
        dominance = (workers[top] / total) * len(workers) if total else 0.0
        clone_name = f"{top}_clone"
        if dominance < self.clone_dominance or clone_name in graph.agents:
            return []
        original = graph.agents[top]
        backend = original.backend
        if hasattr(backend, "clone"):
            backend = backend.clone()  # type: ignore[attr-defined]
        graph.add_agent(Agent(
            clone_name, original.role, original.system_prompt, backend=backend
        ))
        for (src, dst), stats in list(graph.edges.items()):
            if src == top:
                graph.add_edge(clone_name, dst, weight=stats.weight * 0.9)
            elif dst == top:
                graph.add_edge(src, clone_name, weight=stats.weight * 0.9)
        return [f"cloned bottleneck {top} -> {clone_name} ({dominance:.1f}x path-flow)"]

    def evolve(self, graph: AgentGraph) -> list[str]:
        """One evolution step; returns human-readable event descriptions."""
        self._graph = graph
        events = self._resolve_trial()
        events += self._start_trial(graph)
        events += self._maybe_clone(graph)
        return events
