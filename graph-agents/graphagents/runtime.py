"""Execution engine: routes a task through the agent graph.

Routing strategies:

- "softmax" (default): sample the next agent from a softmax over
  (edge weight for this task type) x (1 + PageRank bias). Temperature
  controls exploration; anneal it during training. The only stochastic
  *policy* — required for REINFORCE credit assignment.
- "ucb": UCB1-style optimism — score = weight + pagerank bias +
  c * sqrt(ln(N)/n) where n is the edge's visit count. Exploration is
  principled and self-tuning: untried edges look attractive until proven
  otherwise, no temperature schedule needed.
- "thompson": Bayesian — each edge keeps a Beta(alpha, beta) posterior
  over its success rate per task type; routing samples from the posteriors
  and takes the argmax. Exploration falls out of posterior uncertainty and
  concentrates automatically as evidence accumulates.
- "contextual": LinUCB — each edge fits a linear reward model over the
  *task's features* (its text), so routing generalizes to tasks whose
  label the graph has never seen. The only router here that reads the
  task itself rather than a human-supplied task_type.

Execution upgrades beyond plain chain routing:

- fan-out: with `fanout > 1`, a *frontier* of up to k agents works the task
  each hop. Frontier agents all see the same pre-frontier history (true
  parallel semantics) and, with `parallel=True`, actually run concurrently
  in threads — a real wall-clock win for network-bound LLM backends.
- memory replay: given an ExperienceStore, the runtime occasionally replays
  the best path it has ever recorded for this task type.
- cost accounting: each agent's backend may declare `cost_per_call`; the
  trace accumulates total cost so evaluators can optimize quality-per-cost.

PageRank is computed once per run (edge weights only change between runs),
not once per hop.
"""

from __future__ import annotations

import math
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .agent import Message, Task
from .algorithms import softmax
from .graph import AgentGraph

if TYPE_CHECKING:
    from .memory import ExperienceStore


@dataclass
class Decision:
    """One routing decision: which edge was taken, out of which options.

    This is the substrate for proper policy-gradient learning and for
    policy diagnostics — REINFORCE needs the probabilities the policy
    actually assigned, and entropy needs the option set.
    `probs` is populated by the softmax router (aligned with `options`);
    UCB and Thompson are not stochastic-policy routers, so it is None.
    """

    chosen: tuple[str, str]
    options: list[tuple[str, str]]
    probs: list[float] | None = None


@dataclass
class RunTrace:
    """Everything that happened during one task run."""

    task: Task
    path: list[str] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    edges: list[tuple[str, str]] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    reward: float | None = None
    cost: float = 0.0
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
        strategy: str = "softmax",
        temperature: float = 0.25,
        ucb_c: float = 0.4,
        context_alpha: float = 0.3,
        context_dimensions: int = 32,
        context_use_task_type: bool = True,
        pagerank_bias: float = 0.5,
        fanout: int = 1,
        parallel: bool = False,
        diverse_fanout: bool = True,
        memory: "ExperienceStore | None" = None,
        replay_probability: float = 0.0,
        replay_min_reward: float = 0.75,
        seed: int | None = None,
    ):
        if strategy not in ("softmax", "ucb", "thompson", "contextual"):
            raise ValueError(
                f"unknown strategy {strategy!r}: use 'softmax', 'ucb', "
                "'thompson', or 'contextual'"
            )
        self.graph = graph
        self.max_hops = max_hops
        self.strategy = strategy
        self.temperature = temperature
        self.ucb_c = ucb_c
        self.context_alpha = context_alpha
        self.context_dimensions = context_dimensions
        self.context_use_task_type = context_use_task_type
        self.pagerank_bias = pagerank_bias
        self.fanout = max(1, fanout)
        self.parallel = parallel
        self.diverse_fanout = diverse_fanout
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

    def task_features(self, task: Task) -> dict[int, float]:
        """Feature vector for contextual routing (cached per task object)."""
        from .features import task_features

        cached = task.metadata.get("_features")
        if cached is not None and task.metadata.get("_features_dim") == self.context_dimensions:
            return cached
        vector = task_features(
            task,
            dimensions=self.context_dimensions,
            use_task_type=self.context_use_task_type,
        )
        task.metadata["_features"] = vector
        task.metadata["_features_dim"] = self.context_dimensions
        return vector

    def _base_score(self, src: str, dst: str, task: Task, pr: dict[str, float]) -> float:
        return self.graph.edges[(src, dst)].weight_for(task.task_type) * (
            1.0 + self.pagerank_bias * pr.get(dst, 0.0)
        )

    def _candidate_edges(
        self, frontier: list[str], task: Task, visited: set[str], pr: dict[str, float]
    ) -> list[tuple[float, str, str]]:
        """All (score, src, dst) expansion options, deduped by dst (best src wins)."""
        best: dict[str, tuple[float, str]] = {}
        for src in frontier:
            for dst in self.graph.successors(src):
                if dst in visited:
                    continue
                stats = self.graph.edges[(src, dst)]
                if self.strategy == "thompson":
                    alpha, beta = stats.posterior_for(task.task_type)
                    score = self.rng.betavariate(alpha, beta) * (
                        1.0 + self.pagerank_bias * pr.get(dst, 0.0)
                    )
                elif self.strategy == "contextual":
                    model = stats.contextual_model(self.context_dimensions)
                    score = model.score(self.task_features(task), self.context_alpha) * (
                        1.0 + self.pagerank_bias * pr.get(dst, 0.0)
                    )
                else:
                    score = self._base_score(src, dst, task, pr)
                if self.strategy == "ucb":
                    total = sum(
                        self.graph.edges[(s, d)].visits
                        for s in frontier
                        for d in self.graph.successors(s)
                        if d not in visited
                    )
                    score += self.ucb_c * math.sqrt(
                        math.log(total + math.e) / (stats.visits + 1)
                    )
                if dst not in best or score > best[dst][0]:
                    best[dst] = (score, src)
        options = [(score, src, dst) for dst, (score, src) in best.items()]
        self.rng.shuffle(options)  # random tie-breaking for deterministic scores
        return options

    def _filter_for_diversity(
        self,
        options: list[tuple[float, str, str]],
        taken_communities: set[int],
        communities: dict[str, int],
    ) -> list[tuple[float, str, str]]:
        """Restrict a fan-out pick to communities not already represented.

        Community structure identifies *substitutable* agents: densely
        interconnected agents play the same structural role. Sending two
        members of one community the same task in parallel buys a second
        opinion from the same viewpoint. Preferring an unrepresented
        community buys an actually different one. If every community is
        already covered, this is a no-op and normal scoring resumes.
        """
        fresh = [
            option for option in options
            if communities.get(option[2], -1) not in taken_communities
        ]
        return fresh or options

    def _sample_expansion(
        self,
        frontier: list[str],
        task: Task,
        visited: set[str],
        k: int,
        pr: dict[str, float],
        trace: RunTrace | None = None,
        communities: dict[str, int] | None = None,
    ) -> list[tuple[str, str]]:
        """Choose up to k unique next agents from the frontier's out-edges.

        Records a Decision per pick (chosen edge, option pool, and — for
        the softmax policy — the probabilities it assigned).
        """
        options = self._candidate_edges(frontier, task, visited, pr)
        if not options:
            return []
        diversify = bool(communities) and self.diverse_fanout and k > 1
        taken: set[int] = set()
        chosen: list[tuple[str, str]] = []

        if self.strategy in ("ucb", "thompson", "contextual"):
            options.sort(key=lambda o: -o[0])
            while options and len(chosen) < k:
                pool = (
                    self._filter_for_diversity(options, taken, communities)
                    if diversify else options
                )
                _score, src, dst = pool[0]
                chosen.append((src, dst))
                if trace is not None:
                    trace.decisions.append(Decision(
                        chosen=(src, dst),
                        options=[(s, d) for (_sc, s, d) in options],
                    ))
                if diversify:
                    taken.add(communities.get(dst, -1))
                options = [o for o in options if o[2] != dst]
            return chosen

        while options and len(chosen) < k:
            pool = (
                self._filter_for_diversity(options, taken, communities)
                if diversify else options
            )
            probs = softmax([score for (score, _s, _d) in pool], self.temperature)
            idx = self.rng.choices(range(len(pool)), weights=probs, k=1)[0]
            _score, src, dst = pool[idx]
            if trace is not None:
                trace.decisions.append(Decision(
                    chosen=(src, dst),
                    options=[(s, d) for (_sc, s, d) in pool],
                    probs=list(probs),
                ))
            if diversify:
                taken.add(communities.get(dst, -1))
            options = [o for o in options if o[2] != dst]
            chosen.append((src, dst))
        return chosen

    def choose(
        self,
        task: Task,
        frontier: list[str] | None = None,
        visited: set[str] | None = None,
        k: int = 1,
    ) -> list[tuple[str, str]]:
        """Make routing decisions and execute nothing.

        The policy on its own, for callers that want the graph to decide
        but intend to do the work themselves — see
        `prompts.PromptRouter(execute=False)`, which turns this into a
        decision service for an external prompt platform.
        """
        start = list(frontier) if frontier else [self._pick_entry(task)]
        seen = set(visited) if visited is not None else set(start)
        pr = self.graph.pagerank(task.task_type) if self.pagerank_bias else {}
        return self._sample_expansion(start, task, seen, k, pr)

    # ---- execution -----------------------------------------------------

    def _run_frontier(self, trace: RunTrace, frontier: list[str]) -> None:
        """Execute a frontier: all agents see the same pre-frontier history."""
        snapshot = list(trace.messages)
        agents = [self.graph.agents[name] for name in frontier]
        if self.parallel and len(agents) > 1:
            with ThreadPoolExecutor(max_workers=len(agents)) as pool:
                results = list(
                    pool.map(lambda a: a.handle(trace.task, snapshot), agents)
                )
        else:
            results = [agent.handle(trace.task, snapshot) for agent in agents]
        for agent, message in zip(agents, results):
            trace.path.append(agent.name)
            trace.messages.append(message)
            trace.cost += getattr(agent.backend, "cost_per_call", 0.0)

    def _run_path(self, task: Task, path: tuple[str, ...]) -> RunTrace:
        """Replay a fixed agent sequence (memory exploitation)."""
        trace = RunTrace(task=task, replayed=True)
        for i, name in enumerate(path):
            if name not in self.graph.agents:
                break
            self._run_frontier(trace, [name])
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
        # Structural analysis once per run — edge weights only change
        # between runs, so recomputing per hop would be pure waste.
        pr = self.graph.pagerank(task.task_type)
        communities = (
            self.graph.communities()
            if self.diverse_fanout and self.fanout > 1
            else None
        )

        for _ in range(self.max_hops):
            visited.update(frontier)
            self._run_frontier(trace, frontier)
            if any(self.graph.agents[name].is_terminal for name in frontier):
                break

            expansion = self._sample_expansion(
                frontier, task, visited, self.fanout, pr, trace, communities
            )
            if not expansion:
                break
            trace.edges.extend(expansion)
            # Terminals absorb the whole frontier: once any branch reaches a
            # terminal, converge there instead of fanning out further.
            terminals = [dst for (_s, dst) in expansion if self.graph.agents[dst].is_terminal]
            frontier = [terminals[0]] if terminals else [dst for (_s, dst) in expansion]

        return trace
