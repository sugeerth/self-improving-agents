"""Execution engine: routes a task through the agent graph.

Routing is probabilistic: at each hop the next agent is sampled from a
softmax over (edge weight for this task type) x (1 + PageRank bias of the
candidate). Low temperature = exploit learned routes; high = explore.

Two execution upgrades beyond plain chain routing:

- fan-out: with `fanout > 1`, a *frontier* of up to k agents works the task
  in parallel each hop, and their contributions merge in the shared message
  history (GPTSwarm-style DAG execution, breadth-limited).
- memory replay: given an ExperienceStore, the runtime occasionally replays
  the best path it has ever recorded for this task type instead of
  exploring — memory-backed exploitation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .agent import Message, Task
from .algorithms import softmax
from .graph import AgentGraph

if TYPE_CHECKING:
    from .memory import ExperienceStore


@dataclass
class RunTrace:
    """Everything that happened during one task run."""

    task: Task
    path: list[str] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    edges: list[tuple[str, str]] = field(default_factory=list)
    reward: float | None = None
    replayed: bool = False

    @property
    def edges_used(self) -> list[tuple[str, str]]:
        if self.edges:
            return list(self.edges)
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
        fanout: int = 1,
        memory: "ExperienceStore | None" = None,
        replay_probability: float = 0.0,
        replay_min_reward: float = 0.75,
        seed: int | None = None,
    ):
        self.graph = graph
        self.max_hops = max_hops
        self.temperature = temperature
        self.pagerank_bias = pagerank_bias
        self.fanout = max(1, fanout)
        self.memory = memory
        self.replay_probability = replay_probability
        self.replay_min_reward = replay_min_reward
        self.rng = random.Random(seed)

    # ---- routing primitives -------------------------------------------

    def _pick_entry(self, task: Task) -> str:
        entries = self.graph.entry_agents
        if not entries:
            raise RuntimeError("graph has no entry agent (set is_entry=True on one)")
        return self.rng.choice(entries).name

    def _edge_score(self, src: str, dst: str, task: Task, pr: dict[str, float]) -> float:
        return self.graph.edges[(src, dst)].weight_for(task.task_type) * (
            1.0 + self.pagerank_bias * pr.get(dst, 0.0)
        )

    def _sample_expansion(
        self, frontier: list[str], task: Task, visited: set[str], k: int
    ) -> list[tuple[str, str]]:
        """Sample up to k unique next agents from the frontier's out-edges."""
        pr = self.graph.pagerank(task.task_type)
        candidates: dict[str, tuple[float, str]] = {}  # dst -> (best score, src)
        for src in frontier:
            for dst in self.graph.successors(src):
                if dst in visited:
                    continue
                score = self._edge_score(src, dst, task, pr)
                if dst not in candidates or score > candidates[dst][0]:
                    candidates[dst] = (score, src)

        chosen: list[tuple[str, str]] = []
        pool = list(candidates.items())  # [(dst, (score, src))]
        while pool and len(chosen) < k:
            probs = softmax([score for _dst, (score, _src) in pool], self.temperature)
            idx = self.rng.choices(range(len(pool)), weights=probs, k=1)[0]
            dst, (_score, src) = pool.pop(idx)
            chosen.append((src, dst))
        return chosen

    # ---- execution modes ----------------------------------------------

    def _execute(self, trace: RunTrace, name: str) -> None:
        agent = self.graph.agents[name]
        trace.path.append(name)
        trace.messages.append(agent.handle(trace.task, trace.messages))

    def _run_path(self, task: Task, path: tuple[str, ...]) -> RunTrace:
        """Replay a fixed agent sequence (memory exploitation)."""
        trace = RunTrace(task=task, replayed=True)
        for i, name in enumerate(path):
            if name not in self.graph.agents:
                break
            self._execute(trace, name)
            if i > 0:
                trace.edges.append((path[i - 1], name))
        return trace

    def run(self, task: Task) -> RunTrace:
        """Route the task through the graph until a terminal agent or max_hops."""
        if (
            self.memory is not None
            and self.replay_probability > 0
            and self.rng.random() < self.replay_probability
        ):
            best = self.memory.best_path(task.task_type, self.replay_min_reward)
            if best:
                return self._run_path(task, best)

        trace = RunTrace(task=task)
        frontier = [self._pick_entry(task)]
        visited: set[str] = set()

        for _ in range(self.max_hops):
            terminal_reached = False
            for name in frontier:
                visited.add(name)
                self._execute(trace, name)
                if self.graph.agents[name].is_terminal:
                    terminal_reached = True
            if terminal_reached:
                break

            expansion = self._sample_expansion(frontier, task, visited, self.fanout)
            if not expansion:
                break
            trace.edges.extend(expansion)
            # Terminals absorb the whole frontier: once any branch reaches a
            # terminal, converge there instead of fanning out further.
            terminals = [dst for (_s, dst) in expansion if self.graph.agents[dst].is_terminal]
            frontier = [terminals[0]] if terminals else [dst for (_s, dst) in expansion]

        return trace
