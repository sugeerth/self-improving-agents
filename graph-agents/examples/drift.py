"""Self-healing under drift: the world changes, the graph re-routes.

At epoch 15 the senior coder burns out (skill 0.92 -> 0.2) and the junior
coder levels up (0.38 -> 0.9). The question: does the learned routing
policy notice, or does it keep sending code tasks to the has-been expert?

The result (deterministic, run it):

- softmax routing never recovers — once annealed onto a route it has no
  incentive to re-try edges it wrote off long ago.
- UCB routing recovers within ~2 epochs. Its optimism bonus grows for
  edges that stopped being visited, so when the incumbent's rewards drop,
  the alternative instantly looks attractive again. Exploration is not a
  schedule to tune, it is a standing property of the router.

Run:  python -m examples.drift
"""

from __future__ import annotations

from graphagents import GraphRuntime, SelfImprovementLoop, Task

from examples.demo import SEED, build_graph, greedy_route, make_evaluator

DRIFT_EPOCH = 15
EPOCHS = 45
TASKS = [Task("implement a rate limiter", "code")] * 10


def run(strategy: str, temperature: float = 0.3, ucb_c: float = 0.5):
    graph = build_graph()
    runtime = GraphRuntime(
        graph, max_hops=5, strategy=strategy,
        temperature=temperature, ucb_c=ucb_c, seed=SEED,
    )
    loop = SelfImprovementLoop(
        runtime,
        evaluator=make_evaluator(graph),
        mode="advantage",
        learning_rate=0.35,
        rewire_probability=0.0,
        seed=SEED,
    )
    rewards = []
    for epoch in range(EPOCHS):
        if epoch == DRIFT_EPOCH:  # the world changes under the graph's feet
            graph.agents["senior_coder"].backend.skills["code"] = 0.20
            graph.agents["junior_coder"].backend.skills["code"] = 0.90
        rewards.append(loop.run_epoch(TASKS, epoch=epoch).mean_reward)

    recover_after = None
    for epoch in range(DRIFT_EPOCH + 2, EPOCHS):
        if sum(rewards[epoch - 2:epoch + 1]) / 3 >= 0.8:
            recover_after = epoch - DRIFT_EPOCH
            break
    return {
        "pre": sum(rewards[10:DRIFT_EPOCH]) / 5,
        "dip": min(rewards[DRIFT_EPOCH:DRIFT_EPOCH + 5]),
        "recover": recover_after,
        "final": sum(rewards[-5:]) / 5,
        "route": greedy_route(graph, "code"),
    }


def main() -> None:
    print(f"{'router':<22} {'pre-drift':>9} {'dip':>6} {'recovered':>10} {'final':>6}  route")
    print("-" * 88)
    for label, kwargs in (
        ("softmax (annealed)", {"strategy": "softmax", "temperature": 0.05}),
        ("softmax (warm)", {"strategy": "softmax", "temperature": 0.3}),
        ("ucb", {"strategy": "ucb", "ucb_c": 0.5}),
    ):
        r = run(**kwargs)
        recovered = f"{r['recover']} epochs" if r["recover"] is not None else "never"
        print(
            f"{label:<22} {r['pre']:>9.3f} {r['dip']:>6.3f} {recovered:>10} "
            f"{r['final']:>6.3f}  {' -> '.join(r['route'])}"
        )


if __name__ == "__main__":
    main()
