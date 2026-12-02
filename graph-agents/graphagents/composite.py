"""Hierarchy: a whole agent graph, used as a single agent.

`Agent` requires only `handle(task, history) -> Message`, and a graph run
produces exactly that. So a trained sub-graph can be dropped into a parent
graph as one node, and the parent learns when to route to *the team*
without knowing anything about its internals.

This is what keeps the framework composable as it grows: a flat graph of
40 agents is an unlearnable mess (every edge needs its own evidence),
while a graph of 6 teams, each a graph of 6 agents, has a tractable number
of decisions at every level — and each level learns independently from its
own reward signal.
"""

from __future__ import annotations

from .agent import Agent, Message, Task
from .graph import AgentGraph
from .runtime import GraphRuntime


class SubgraphAgent(Agent):
    """An agent whose behavior is an entire nested graph."""

    def __init__(
        self,
        name: str,
        role: str,
        graph: AgentGraph,
        runtime: GraphRuntime | None = None,
        is_entry: bool = False,
        is_terminal: bool = False,
        summarize: bool = True,
    ):
        super().__init__(
            name, role,
            system_prompt=f"{name} is a team of {len(graph.agents)} agents.",
            is_entry=is_entry, is_terminal=is_terminal,
        )
        self.graph = graph
        self.runtime = runtime or GraphRuntime(graph, seed=0)
        self.summarize = summarize
        self.last_trace = None

    @property
    def cost_per_call(self) -> float:
        """The team's cost is what its members actually spent."""
        return self.last_trace.cost if self.last_trace else 0.0

    def handle(self, task: Task, history: list[Message]) -> Message:
        # The inner graph gets its own task carrying the parent's context,
        # so the sub-team can condition on what happened upstream without
        # sharing the parent's message list.
        inner = Task(
            prompt=task.prompt,
            task_type=task.task_type,
            metadata={**task.metadata, "parent_history": len(history)},
        )
        trace = self.runtime.run(inner)
        self.last_trace = trace
        content = trace.final_output
        if self.summarize:
            members = " -> ".join(trace.path)
            content = f"[{self.name} via {members}] {content}"
        return Message(sender=self.name, content=content, task_type=task.task_type)

    def __repr__(self) -> str:
        return f"SubgraphAgent({self.name!r}, agents={len(self.graph.agents)})"
