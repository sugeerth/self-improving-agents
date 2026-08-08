"""Execution engine: routes a task through the agent graph.

Routing is probabilistic: at each hop the next agent is sampled from a
softmax over (edge weight for this task type) x (1 + PageRank bias of the
candidate). Low temperature = exploit learned routes; high = explore.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .agent import Message, Task
from .algorithms import softmax
from .graph import AgentGraph


@dataclass
class RunTrace:
    """Everything that happened during one task run."""

    task: Task
    path: list[str] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    reward: float | None = None

    @property
    def edges_used(self) -> list[tuple[str, str]]:
        return list(zip(self.path, self.path[1:]))

    @property
    def final_output(self) -> str:
        return self.messages[-1].content if self.messages else ""


class GraphRuntime:
    """Runs tasks through an AgentGraph."""

    def __init__(
        self,
        graph: AgentGraph,
        max_hops: int = 6,
        temperature: float = 0.25,
        pagerank_bias: float = 0.5,
        seed: int | None = None,
    ):
        self.graph = graph
        self.max_hops = max_hops
        self.temperature = temperature
        self.pagerank_bias = pagerank_bias
        self.rng = random.Random(seed)

    def _pick_entry(self, task: Task) -> str:
        entries = self.graph.entry_agents
        if not entries:
            raise RuntimeError("graph has no entry agent (set is_entry=True on one)")
        return self.rng.choice(entries).name

    def _pick_next(self, current: str, task: Task, visited: set[str]) -> str | None:
        candidates = [
            dst for dst in self.graph.successors(current) if dst not in visited
        ]
        if not candidates:
            return None
        pr = self.graph.pagerank(task.task_type)
        scores = [
            self.graph.edges[(current, dst)].weight_for(task.task_type)
            * (1.0 + self.pagerank_bias * pr.get(dst, 0.0))
            for dst in candidates
        ]
        probs = softmax(scores, temperature=self.temperature)
        return self.rng.choices(candidates, weights=probs, k=1)[0]

    def run(self, task: Task) -> RunTrace:
        """Route the task hop by hop until a terminal agent or max_hops."""
        trace = RunTrace(task=task)
        current = self._pick_entry(task)
        visited: set[str] = set()

        for _ in range(self.max_hops):
            agent = self.graph.agents[current]
            trace.path.append(current)
            visited.add(current)
            trace.messages.append(agent.handle(task, trace.messages))

            if agent.is_terminal:
                break
            nxt = self._pick_next(current, task, visited)
            if nxt is None:
                break
            current = nxt

        return trace
