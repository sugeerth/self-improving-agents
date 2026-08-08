"""The graph layer: agents as nodes, learnable weighted edges between them.

Edge weights are kept per task type (with a shared default), so the graph
can learn that "code" tasks should flow through different agents than
"research" tasks. This is the state the self-improvement loop optimizes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .agent import Agent
from . import algorithms


@dataclass
class EdgeStats:
    """Learnable statistics for one directed edge.

    Three learning surfaces live here:
    - weight / by_type: point estimates in [0, 1] (EMA / advantage /
      REINFORCE updates)
    - posterior: per-task-type Beta(alpha, beta) posteriors for Thompson
      sampling ("*" is the all-types fallback)
    - grad_sq: accumulated squared gradient for AdaGrad-style adaptive
      step sizes
    """

    weight: float = 0.5           # global prior, updated by all task types
    by_type: dict = field(default_factory=dict)   # task_type -> learned weight
    visits: int = 0
    total_reward: float = 0.0
    posterior: dict = field(default_factory=dict)  # task_type -> [alpha, beta]
    grad_sq: float = 0.0
    model: object = None          # LinUCBModel, for contextual routing

    def contextual_model(self, dimensions: int):
        """Lazily create this edge's linear reward model."""
        from .contextual import LinUCBModel

        if self.model is None or getattr(self.model, "dimensions", None) != dimensions:
            self.model = LinUCBModel(dimensions=dimensions)
        return self.model

    def weight_for(self, task_type: str) -> float:
        return self.by_type.get(task_type, self.weight)

    def posterior_for(self, task_type: str) -> tuple[float, float]:
        alpha, beta = self.posterior.get(task_type, self.posterior.get("*", (1.0, 1.0)))
        return alpha, beta

    def observe_bernoulli(self, task_type: str, reward: float) -> None:
        """Update the Beta posteriors with a [0, 1] reward (fractional
        Bernoulli evidence: alpha += r, beta += 1 - r)."""
        for key in (task_type, "*"):
            alpha, beta = self.posterior.get(key, (1.0, 1.0))
            self.posterior[key] = [alpha + reward, beta + (1.0 - reward)]


class AgentGraph:
    """A directed, weighted multigraph of agents."""

    def __init__(self):
        self.agents: dict[str, Agent] = {}
        self.edges: dict[tuple[str, str], EdgeStats] = {}

    # ---- construction -------------------------------------------------

    def add_agent(self, agent: Agent) -> Agent:
        if agent.name in self.agents:
            raise ValueError(f"agent {agent.name!r} already in graph")
        self.agents[agent.name] = agent
        return agent

    def add_edge(self, src: str, dst: str, weight: float = 0.5) -> EdgeStats:
        if src not in self.agents or dst not in self.agents:
            raise KeyError(f"both endpoints must exist: {src!r} -> {dst!r}")
        if src == dst:
            raise ValueError("self-loops are not allowed")
        stats = self.edges.setdefault((src, dst), EdgeStats(weight=weight))
        return stats

    def remove_edge(self, src: str, dst: str) -> None:
        self.edges.pop((src, dst), None)

    def successors(self, name: str) -> list[str]:
        return [dst for (src, dst) in self.edges if src == name]

    @property
    def entry_agents(self) -> list[Agent]:
        return [a for a in self.agents.values() if a.is_entry]

    # ---- graph intelligence -------------------------------------------

    def _edge_weights(self, task_type: str | None = None) -> dict[tuple[str, str], float]:
        if task_type is None:
            return {k: max(v.weight, 1e-6) for k, v in self.edges.items()}
        return {k: max(v.weight_for(task_type), 1e-6) for k, v in self.edges.items()}

    def pagerank(self, task_type: str | None = None) -> dict[str, float]:
        """Structural importance of each agent under current edge weights."""
        return algorithms.pagerank(list(self.agents), self._edge_weights(task_type))

    def communities(self) -> dict[str, int]:
        """Emergent agent teams via label propagation.

        Load-bearing, not decorative: agents that end up in the same
        community are densely interconnected and therefore *substitutable*
        — routing a parallel frontier to two of them buys redundancy, not
        information. The runtime uses this to diversify fan-out.
        """
        return algorithms.label_propagation(list(self.agents), self._edge_weights())

    def bottlenecks(self, flow_only: bool = True) -> dict[str, float]:
        """Betweenness centrality — agents most shortest paths pass through.

        By default this is restricted to **entry -> terminal** paths, i.e.
        the routes tasks can actually take. That restriction is the whole
        difference between a number and a meaningful one: all-pairs
        betweenness rewards an agent for sitting between two peripheral
        agents on a route no task ever runs, and in this framework it
        demonstrably crowned the weakest agents in the graph.

        Pass `flow_only=False` for the classical all-pairs measure.
        """
        sources = [a.name for a in self.entry_agents] or None
        targets = [n for n, a in self.agents.items() if a.is_terminal] or None
        if not flow_only:
            sources = targets = None
        return algorithms.betweenness_centrality(
            list(self.agents), self._edge_weights(), sources=sources, targets=targets
        )

    def algebraic_connectivity(self) -> float:
        """Fiedler value — spectral structural health (0.0 = disconnected)."""
        return algorithms.algebraic_connectivity(list(self.agents), self._edge_weights())

    def severs_completion(self, edge: tuple[str, str]) -> bool:
        """Would removing `edge` leave some entry agent unable to reach any
        terminal agent?

        A graph that prunes itself can otherwise cut its own throat: the
        naive "keep at least one outgoing edge" rule happily removes the
        single link joining two halves of a chain, after which every run
        dead-ends at max_hops. This is that safety property, checked
        properly with reachability rather than approximated with degree.
        """
        terminals = {name for name, agent in self.agents.items() if agent.is_terminal}
        if not terminals:
            return False
        for entry in self.entry_agents:
            reached = algorithms.reachable_from([entry.name], self.edges, skip=edge)
            if not (reached & terminals):
                return True
        return False

    def analytics_report(self) -> str:
        """Human-readable summary of the graph's current structure."""
        pr = self.pagerank()
        bc = self.bottlenecks()
        comms = self.communities()
        lines = ["Agent graph analytics", "=" * 40]
        lines.append(
            f"agents: {len(self.agents)}  edges: {len(self.edges)}  "
            f"algebraic connectivity: {self.algebraic_connectivity():.3f}"
        )
        lines.append("\nPageRank (importance):")
        for name, score in sorted(pr.items(), key=lambda kv: -kv[1]):
            lines.append(f"  {name:<14} {score:.3f}")
        lines.append("\nBetweenness (bottlenecks):")
        for name, score in sorted(bc.items(), key=lambda kv: -kv[1])[:5]:
            lines.append(f"  {name:<14} {score:.1f}")
        lines.append("\nCommunities (teams):")
        by_comm: dict[int, list[str]] = {}
        for name, comm in comms.items():
            by_comm.setdefault(comm, []).append(name)
        for comm, members in sorted(by_comm.items()):
            lines.append(f"  team {comm}: {', '.join(sorted(members))}")
        return "\n".join(lines)
