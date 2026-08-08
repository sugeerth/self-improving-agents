"""Benchmark: does the graph intelligence actually pay for itself?

Runs the same simulated world and task stream under four routing policies
and compares final performance:

  random     uniform random routing, no learning (the null hypothesis)
  static     fixed uniform weights, PageRank-biased softmax, no learning
  ema        v0.1: EMA edge reinforcement + prune/rewire
  full       v0.2: advantage learning + annealing + memory replay + evolution

Run:  python -m examples.benchmark
"""

from __future__ import annotations

from graphagents import (
    AgentEvolver,
    ExperienceStore,
    GraphRuntime,
    SelfImprovementLoop,
    Task,
)

from examples.demo import SEED, build_graph, greedy_route, make_evaluator

EPOCHS = 15
TASKS = (
    [Task("implement a rate limiter", "code")] * 4
    + [Task("survey graph-based agent papers", "research")] * 4
    + [Task("analyze routing telemetry", "analysis")] * 4
)
SPECIALISTS = {"code": "senior_coder", "research": "researcher", "analysis": "data_analyst"}


def run_policy(name: str) -> dict:
    graph = build_graph()
    evaluator = make_evaluator(graph)

    if name == "random":
        runtime = GraphRuntime(graph, max_hops=5, temperature=50.0, pagerank_bias=0.0, seed=SEED)
        loop = SelfImprovementLoop(runtime, evaluator, learning_rate=0.0, rewire_probability=0.0, seed=SEED)
        history = loop.train(TASKS, epochs=EPOCHS, verbose=False)
    elif name == "static":
        runtime = GraphRuntime(graph, max_hops=5, temperature=0.3, seed=SEED)
        loop = SelfImprovementLoop(runtime, evaluator, learning_rate=0.0, rewire_probability=0.0, seed=SEED)
        history = loop.train(TASKS, epochs=EPOCHS, verbose=False)
    elif name == "ema":
        runtime = GraphRuntime(graph, max_hops=5, temperature=0.3, seed=SEED)
        loop = SelfImprovementLoop(
            runtime, evaluator, mode="ema", learning_rate=0.35,
            prune_threshold=0.28, prune_min_visits=6, rewire_probability=0.2, seed=SEED,
        )
        history = loop.train(TASKS, epochs=EPOCHS, verbose=False)
    elif name == "full":
        memory = ExperienceStore()
        runtime = GraphRuntime(
            graph, max_hops=5, temperature=0.3, seed=SEED,
            memory=memory, replay_probability=0.25, replay_min_reward=0.8,
        )
        loop = SelfImprovementLoop(
            runtime, evaluator, mode="advantage", learning_rate=0.35,
            prune_threshold=0.28, prune_min_visits=6, rewire_probability=0.2,
            memory=memory, evolver=AgentEvolver(seed=SEED), seed=SEED,
        )
        history = loop.train(TASKS, epochs=EPOCHS, verbose=False, anneal_to=0.06)
    else:
        raise ValueError(name)

    tail = history[-3:]
    accuracy = sum(
        SPECIALISTS[task_type] in greedy_route(graph, task_type)
        for task_type in SPECIALISTS
    ) / len(SPECIALISTS)
    return {
        "first": history[0].mean_reward,
        "final": sum(s.mean_reward for s in tail) / len(tail),
        "best": max(s.best_reward for s in history),
        "route_accuracy": accuracy,
        "edges": len(graph.edges),
    }


def main() -> None:
    print(f"{'policy':<9} {'epoch-0':>8} {'final':>8} {'best':>6} {'routes':>7} {'edges':>6}")
    print("-" * 48)
    results = {}
    for name in ("random", "static", "ema", "full"):
        r = run_policy(name)
        results[name] = r
        print(
            f"{name:<9} {r['first']:>8.3f} {r['final']:>8.3f} {r['best']:>6.2f} "
            f"{r['route_accuracy']:>6.0%} {r['edges']:>6}"
        )
    baseline = results["random"]["final"]
    print()
    for name in ("static", "ema", "full"):
        gain = (results[name]["final"] - baseline) / baseline * 100
        print(f"{name:<9} {gain:+.0f}% vs random routing")


if __name__ == "__main__":
    main()
