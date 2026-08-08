"""Meta-optimization: a tournament tunes the improvement loop itself.

A population of candidates trains in parallel worlds, each with its own
hyperparameters (learning rate, UCB exploration, rewire rate...) and its
own learned graph state. Each generation, the bottom half is replaced by
copies of the top half — inheriting the winner's learned graph (exploit)
with perturbed hyperparameters (explore). PBT-lite, over the graph.

Run:  python -m examples.tournament_demo
"""

from __future__ import annotations

from graphagents import Task, Tournament

from examples.demo import SEED, build_graph, make_evaluator

TASKS = (
    [Task("implement a rate limiter", "code")] * 4
    + [Task("survey graph-based agent papers", "research")] * 4
    + [Task("analyze routing telemetry", "analysis")] * 4
)


def main() -> None:
    tournament = Tournament(
        graph_factory=build_graph,
        evaluator_factory=lambda graph: make_evaluator(graph, seed=SEED),
        tasks=TASKS,
        param_space={
            "learning_rate": (0.1, 0.6),
            "ucb_c": (0.1, 0.9),
            "rewire_probability": (0.0, 0.4),
            "prune_threshold": (0.1, 0.35),
        },
        population=6,
        epochs_per_generation=4,
        strategy="ucb",
        seed=SEED,
    )
    result = tournament.run(generations=5)
    best = result.best
    print()
    print(f"winner: lineage {best.lineage}, score {best.score:.3f}")
    print("params:")
    for name, value in sorted(best.params.items()):
        print(f"  {name:<20} {value:.3f}")
    gen0_best = max(c.score for c in result.generations[0])
    print(f"\nbest score: {gen0_best:.3f} (gen 0)  ->  {best.score:.3f} (final)")


if __name__ == "__main__":
    main()
