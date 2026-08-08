"""Estimate a router you have not run — and check the estimate is right.

Switching routing policy on a real agent graph is expensive: you have to
run it, and every run costs model calls. Off-policy evaluation answers
"what would policy B score?" from logs policy A already produced.

This experiment validates the estimators rather than trusting them:

  1. train a graph, then freeze it
  2. LOG runs under an exploratory policy (temperature 0.40), recording
     the probability it assigned to each decision
  3. ESTIMATE the value of a greedier policy (temperature 0.05) from those
     logs alone, via IPS / SNIPS / doubly-robust
  4. actually RUN the greedy policy and measure its true value
  5. compare — the estimate is only useful if it lands near the truth

Also reports effective sample size, the diagnostic that says whether an
estimate rests on real data or on a handful of lucky logged decisions.

Run:  python -m examples.offpolicy_demo
"""

from __future__ import annotations

import statistics

from graphagents import (
    DecisionLog,
    GraphRuntime,
    SelfImprovementLoop,
    Task,
    bootstrap_mean,
    doubly_robust,
    effective_sample_size,
    ips,
    snips,
    softmax_policy,
)

from examples.demo import build_graph, make_evaluator

SEEDS = list(range(8))
TRAIN_EPOCHS = 8
LOG_RUNS = 240
TRUTH_RUNS = 240
LOGGING_TEMPERATURE = 0.40
TARGET_TEMPERATURE = 0.05

TASKS = [
    Task("implement a rate limiter", "code"),
    Task("survey graph-based agent papers", "research"),
    Task("analyze routing telemetry", "analysis"),
]


def one_seed(seed: int) -> dict:
    graph = build_graph()
    evaluate = make_evaluator(graph, seed=seed)

    # 1. Train, then freeze the graph: the policies compared below must be
    #    fixed, or the "target policy" is a moving object and no estimator
    #    can be checked against anything.
    runtime = GraphRuntime(graph, max_hops=5, temperature=0.3, seed=seed)
    loop = SelfImprovementLoop(
        runtime, evaluate, mode="ema", learning_rate=0.3,
        rewire_probability=0.0, prune_min_visits=999, seed=seed,
    )
    loop.train(TASKS * 4, epochs=TRAIN_EPOCHS, verbose=False)

    # 2. Log under the exploratory policy (no learning from here on).
    log = DecisionLog()
    logger = GraphRuntime(
        graph, max_hops=5, temperature=LOGGING_TEMPERATURE, pagerank_bias=0.0, seed=seed + 100
    )
    logged_rewards = []
    for i in range(LOG_RUNS):
        trace = logger.run(TASKS[i % len(TASKS)])
        trace.reward = evaluate(trace)
        logged_rewards.append(trace.reward)
        log.record_trace(trace)

    # 3. Estimate the greedy policy's value from those logs alone.
    target = softmax_policy(graph, temperature=TARGET_TEMPERATURE)
    estimates = {
        "IPS": ips(log, target),
        "SNIPS": snips(log, target),
        "DR": doubly_robust(log, target),
    }
    ess = effective_sample_size(log, target)

    # 4. Ground truth: actually run the greedy policy.
    greedy = GraphRuntime(
        graph, max_hops=5, temperature=TARGET_TEMPERATURE, pagerank_bias=0.0, seed=seed + 200
    )
    truth = statistics.mean(
        evaluate(greedy.run(TASKS[i % len(TASKS)])) for i in range(TRUTH_RUNS)
    )

    return {
        "logging_value": statistics.mean(logged_rewards),
        "truth": truth,
        "ess": ess,
        **estimates,
    }


def main() -> None:
    print("Off-policy evaluation: estimate a policy from another policy's logs")
    print(f"{len(SEEDS)} seeds | log {LOG_RUNS} runs at T={LOGGING_TEMPERATURE} "
          f"-> estimate T={TARGET_TEMPERATURE}\n")

    runs = [one_seed(seed) for seed in SEEDS]
    truth = [r["truth"] for r in runs]
    logging_value = [r["logging_value"] for r in runs]

    print(f"logging policy actual value   {bootstrap_mean(logging_value)}")
    print(f"target policy TRUE value      {bootstrap_mean(truth)}")
    print()
    print(f"{'estimator':<12} {'estimate':>26} {'mean abs error':>15}")
    print("-" * 56)
    for name in ("IPS", "SNIPS", "DR"):
        values = [r[name] for r in runs]
        error = statistics.mean(abs(v - t) for v, t in zip(values, truth))
        print(f"{name:<12} {str(bootstrap_mean(values)):>26} {error:>15.4f}")

    print()
    print(f"effective sample size {statistics.mean(r['ess'] for r in runs):.0f} "
          f"of {LOG_RUNS} logged decisions")
    print(
        "\nThe gap between the logging policy's own value and the target's true\n"
        "value is what the estimators have to bridge — reproducing the logging\n"
        "value would be a failure, not a success."
    )


if __name__ == "__main__":
    main()
