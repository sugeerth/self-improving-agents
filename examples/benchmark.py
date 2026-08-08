"""Benchmark: does the graph intelligence actually pay for itself?

Runs the same simulated world and task stream under five routing policies,
across multiple seeds, and reports mean ± std — so the numbers are
defensible, not one lucky rollout.

  random      uniform random routing, no learning (the null hypothesis)
  static      fixed uniform weights, PageRank-biased softmax, no learning
  ema         v0.1: EMA edge reinforcement + prune/rewire
  full        v0.2: advantage learning + annealing + memory replay + evolution
  full-ucb    v0.3: the full stack on UCB routing — principled optimism
              instead of a temperature schedule

Run:  python -m examples.benchmark
"""

from __future__ import annotations

import statistics

from graphagents import (
    AgentEvolver,
    ExperienceStore,
    GraphRuntime,
    SelfImprovementLoop,
    Task,
)

from examples.demo import build_graph, greedy_route, make_evaluator

EPOCHS = 15
SEEDS = list(range(8))
TASKS = (
    [Task("implement a rate limiter", "code")] * 4
    + [Task("survey graph-based agent papers", "research")] * 4
    + [Task("analyze routing telemetry", "analysis")] * 4
)
SPECIALISTS = {"code": "senior_coder", "research": "researcher", "analysis": "data_analyst"}


def run_policy(name: str, seed: int) -> dict:
    graph = build_graph()
    evaluator = make_evaluator(graph, seed=seed)
    anneal_to = None

    if name == "random":
        runtime = GraphRuntime(graph, max_hops=5, temperature=50.0, pagerank_bias=0.0, seed=seed)
        loop = SelfImprovementLoop(runtime, evaluator, learning_rate=0.0, rewire_probability=0.0, seed=seed)
    elif name == "static":
        runtime = GraphRuntime(graph, max_hops=5, temperature=0.3, seed=seed)
        loop = SelfImprovementLoop(runtime, evaluator, learning_rate=0.0, rewire_probability=0.0, seed=seed)
    elif name == "ema":
        runtime = GraphRuntime(graph, max_hops=5, temperature=0.3, seed=seed)
        loop = SelfImprovementLoop(
            runtime, evaluator, mode="ema", learning_rate=0.35,
            prune_threshold=0.28, prune_min_visits=6, rewire_probability=0.2, seed=seed,
        )
    elif name in ("full", "full-ucb"):
        memory = ExperienceStore()
        strategy = "ucb" if name == "full-ucb" else "softmax"
        runtime = GraphRuntime(
            graph, max_hops=5, strategy=strategy, temperature=0.3, ucb_c=0.5, seed=seed,
            memory=memory, replay_probability=0.25, replay_min_reward=0.8,
        )
        loop = SelfImprovementLoop(
            runtime, evaluator, mode="advantage", learning_rate=0.35,
            prune_threshold=0.28, prune_min_visits=6, rewire_probability=0.2,
            memory=memory, evolver=AgentEvolver(seed=seed), seed=seed,
        )
        if strategy == "softmax":
            anneal_to = 0.06
    else:
        raise ValueError(name)

    history = loop.train(TASKS, epochs=EPOCHS, verbose=False, anneal_to=anneal_to)
    tail = history[-3:]
    accuracy = sum(
        SPECIALISTS[task_type] in greedy_route(graph, task_type)
        for task_type in SPECIALISTS
    ) / len(SPECIALISTS)
    return {
        "final": sum(s.mean_reward for s in tail) / len(tail),
        "route_accuracy": accuracy,
    }


def main() -> None:
    print(f"{len(SEEDS)} seeds x {EPOCHS} epochs x {len(TASKS)} tasks per epoch\n")
    print(f"{'policy':<10} {'final reward':>16} {'routes':>8}")
    print("-" * 38)
    summary = {}
    for name in ("random", "static", "ema", "full", "full-ucb"):
        finals, accuracies = [], []
        for seed in SEEDS:
            r = run_policy(name, seed)
            finals.append(r["final"])
            accuracies.append(r["route_accuracy"])
        mean = statistics.mean(finals)
        std = statistics.pstdev(finals)
        summary[name] = mean
        print(f"{name:<10} {mean:>9.3f} ± {std:.3f} {statistics.mean(accuracies):>7.0%}")
    baseline = summary["random"]
    print()
    for name in ("static", "ema", "full", "full-ucb"):
        print(f"{name:<10} {(summary[name] - baseline) / baseline * 100:+.0f}% vs random routing")


if __name__ == "__main__":
    main()
