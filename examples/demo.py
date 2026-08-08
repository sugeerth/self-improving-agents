"""Self-improving graph agents — runnable demo (no API key needed).

Builds a graph of simulated agents with different hidden skills, routes a
stream of mixed tasks through it, and lets the self-improvement loop learn
which routes work: edge weights are reinforced by outcome, weak edges get
pruned, and exploratory edges get added.

Run:  python -m examples.demo
"""

from __future__ import annotations

import random

from graphagents import (
    Agent,
    AgentEvolver,
    AgentGraph,
    ExperienceStore,
    GraphRuntime,
    MockBackend,
    SelfImprovementLoop,
    Task,
    render_html,
    save_state,
)
from graphagents.runtime import RunTrace

SEED = 42


def build_graph() -> AgentGraph:
    graph = AgentGraph()

    def agent(name, role, skills=None, **kw):
        return graph.add_agent(
            Agent(name, role, backend=MockBackend(skills or {}, default_skill=0.3), **kw)
        )

    agent("dispatcher", "task router", is_entry=True)
    agent("senior_coder", "expert software engineer", {"code": 0.92})
    agent("junior_coder", "junior software engineer", {"code": 0.38})
    agent("researcher", "domain researcher", {"research": 0.90})
    agent("intern", "research intern", {"research": 0.32})
    agent("data_analyst", "data analyst", {"analysis": 0.88})
    agent("reviewer", "quality reviewer", {"code": 0.62, "research": 0.62, "analysis": 0.62})
    agent("publisher", "final formatter", is_terminal=True)

    workers = ["senior_coder", "junior_coder", "researcher", "intern", "data_analyst"]
    for worker in workers:
        graph.add_edge("dispatcher", worker)          # uniform prior: no idea who's good
        graph.add_edge(worker, "reviewer")
        graph.add_edge(worker, "publisher")
    graph.add_edge("reviewer", "publisher")
    return graph


def make_evaluator(graph: AgentGraph, seed: int = SEED):
    """Score a run by the (hidden) skill of the agents that did the work."""
    rng = random.Random(seed)

    def evaluate(trace: RunTrace) -> float:
        workers = [
            name for name in trace.path
            if not graph.agents[name].is_entry and not graph.agents[name].is_terminal
        ]
        if not workers:
            return 0.05
        skills = [
            graph.agents[name].backend.skill_for(trace.task.task_type)  # type: ignore[attr-defined]
            for name in workers
        ]
        base = sum(skills) / len(skills)
        noise = rng.uniform(-0.05, 0.05)
        return max(0.0, min(1.0, base + noise))

    return evaluate


def greedy_route(graph: AgentGraph, task_type: str, start: str = "dispatcher") -> list[str]:
    """The route the graph would take with exploration turned off."""
    path, current, visited = [start], start, {start}
    while not graph.agents[current].is_terminal:
        candidates = [d for d in graph.successors(current) if d not in visited]
        if not candidates:
            break
        current = max(
            candidates, key=lambda d: graph.edges[(current, d)].weight_for(task_type)
        )
        path.append(current)
        visited.add(current)
    return path


def main() -> None:
    graph = build_graph()
    memory = ExperienceStore()
    runtime = GraphRuntime(
        graph, max_hops=5, strategy="ucb", ucb_c=0.5, seed=SEED,
        memory=memory, replay_probability=0.25, replay_min_reward=0.8,
    )
    loop = SelfImprovementLoop(
        runtime,
        evaluator=make_evaluator(graph),
        mode="advantage",
        learning_rate=0.35,
        prune_threshold=0.28,
        prune_min_visits=6,
        rewire_probability=0.2,
        memory=memory,
        evolver=AgentEvolver(seed=SEED),
        seed=SEED,
    )

    tasks = (
        [Task("implement a rate limiter", "code")] * 4
        + [Task("survey graph-based agent papers", "research")] * 4
        + [Task("analyze routing telemetry", "analysis")] * 4
    )

    print("BEFORE training")
    print(graph.analytics_report())
    print()

    history = loop.train(tasks, epochs=15)  # UCB needs no temperature schedule

    print()
    print("AFTER training")
    print(graph.analytics_report())

    first, last = history[0], history[-1]
    print()
    print(f"mean reward: {first.mean_reward:.3f} (epoch 0)  ->  {last.mean_reward:.3f} (epoch {last.epoch})")
    print(f"edges: {len(build_graph().edges)} initial  ->  {last.edges} after prune/rewire")
    print()
    print("learned routes (greedy):")
    for task_type in ("code", "research", "analysis"):
        print(f"  {task_type:<9} {' -> '.join(greedy_route(graph, task_type))}")

    save_state(graph, "learned_graph.json")
    report = render_html(
        graph,
        history,
        "graph_report.html",
        edge_history=loop.edge_history,
        routes={t: greedy_route(graph, t) for t in ("code", "research", "analysis")},
    )
    print(f"\nsaved learned state to learned_graph.json; report at {report}")


if __name__ == "__main__":
    main()
