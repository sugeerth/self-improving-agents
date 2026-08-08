"""Can the graph route a task nobody labelled?

Every other router in this framework keys on `task.task_type` — a label a
human attaches. Give it a task type it has never seen and it has no
opinion at all; it falls back to whatever the global prior says.

Contextual (LinUCB) routing keys on the task's *text*. This experiment
asks whether that actually buys generalization, by splitting task types:

  TRAIN on:  code / research / analysis
  TEST on:   an unseen type whose wording overlaps the training tasks

The test tasks are never trained on and their label never appears during
training, so a task-type router is routing blind. Reported as reward on
held-out tasks, and as how often the true specialist is chosen.

Run:  python -m examples.generalization
"""

from __future__ import annotations

import statistics

from graphagents import (
    Agent,
    AgentGraph,
    GraphRuntime,
    MockBackend,
    SelfImprovementLoop,
    Task,
    bootstrap_mean,
    paired_difference,
)

SEEDS = list(range(10))
EPOCHS = 14

# Domain vocabularies. Held-out tasks reuse this vocabulary but never the
# exact prompts or the training labels — so generalization has to come
# from word overlap, which is exactly what a hashed bag-of-words supports.
TRAIN_TASKS = [
    Task("implement a python function for rate limiting code", "code"),
    Task("debug the python code and fix the failing function", "code"),
    Task("refactor this python module code into functions", "code"),
    Task("survey the research literature and cite papers", "research"),
    Task("review published papers and summarize the literature", "research"),
    Task("find research papers citing this literature survey", "research"),
    Task("analyze the dataset statistics and chart metrics", "analysis"),
    Task("compute summary statistics over the metrics dataset", "analysis"),
    Task("chart the dataset metrics and analyze trends", "analysis"),
]

# Unseen task_type ("unlabelled"), wording drawn from the same domains.
HELD_OUT = [
    (Task("write a python function to cache code results", "unlabelled"), "senior_coder"),
    (Task("fix the failing python code in this function", "unlabelled"), "senior_coder"),
    (Task("summarize the research literature in these papers", "unlabelled"), "researcher"),
    (Task("cite papers from the published research survey", "unlabelled"), "researcher"),
    (Task("analyze dataset metrics and compute statistics", "unlabelled"), "data_analyst"),
    (Task("chart the metrics dataset statistics", "unlabelled"), "data_analyst"),
]

SPECIALIST_SKILL = {"senior_coder": 0.92, "researcher": 0.90, "data_analyst": 0.88}


def build_graph() -> AgentGraph:
    """Specialists whose skill is keyed to the *true* domain of a task."""
    graph = AgentGraph()
    graph.add_agent(Agent("dispatcher", "router", is_entry=True))
    for name, skill in SPECIALIST_SKILL.items():
        graph.add_agent(Agent(name, "specialist", backend=MockBackend(default_skill=0.25)))
        graph.add_edge("dispatcher", name)
        graph.add_edge(name, "publisher") if "publisher" in graph.agents else None
    graph.add_agent(Agent("publisher", "formatter", is_terminal=True))
    for name in SPECIALIST_SKILL:
        graph.add_edge(name, "publisher")
    return graph


def true_domain(task: Task) -> str:
    """Which specialist *should* handle this, judged from its words."""
    text = task.prompt.lower()
    scores = {
        "senior_coder": sum(w in text for w in ("python", "code", "function", "debug", "refactor")),
        "researcher": sum(w in text for w in ("research", "literature", "papers", "cite", "survey", "published")),
        "data_analyst": sum(w in text for w in ("dataset", "statistics", "metrics", "chart", "analyze", "compute")),
    }
    return max(scores, key=scores.get)


def evaluator(trace) -> float:
    """Reward = the right specialist handled it."""
    wanted = true_domain(trace.task)
    workers = [n for n in trace.path if n in SPECIALIST_SKILL]
    if not workers:
        return 0.05
    return statistics.mean(
        SPECIALIST_SKILL[n] if n == wanted else 0.20 for n in workers
    )


def run(strategy: str, seed: int) -> dict:
    graph = build_graph()
    runtime = GraphRuntime(
        graph, max_hops=4, strategy=strategy, ucb_c=0.5,
        context_alpha=0.35, context_use_task_type=False, seed=seed,
    )
    loop = SelfImprovementLoop(
        runtime, evaluator, mode="ema", learning_rate=0.3,
        rewire_probability=0.0, prune_min_visits=999, seed=seed,
    )
    loop.train(TRAIN_TASKS, epochs=EPOCHS, verbose=False)

    # Freeze exploration, then evaluate on the unseen task type.
    runtime.context_alpha = 0.0
    runtime.ucb_c = 0.0
    runtime.temperature = 0.02
    rewards, correct = [], 0
    for task, wanted in HELD_OUT:
        trace = runtime.run(task)
        rewards.append(evaluator(trace))
        correct += wanted in trace.path
    return {"reward": statistics.mean(rewards), "accuracy": correct / len(HELD_OUT)}


def main() -> None:
    print("Generalization to an UNSEEN task type")
    print(f"{len(TRAIN_TASKS)} training tasks (3 labelled types) x {EPOCHS} epochs, "
          f"{len(SEEDS)} seeds")
    print(f"evaluated on {len(HELD_OUT)} held-out tasks labelled 'unlabelled'\n")
    print(f"{'router':<12} {'held-out reward':>26} {'specialist chosen':>18}")
    print("-" * 60)

    results = {}
    for strategy in ("ucb", "thompson", "contextual"):
        runs = [run(strategy, seed) for seed in SEEDS]
        rewards = [r["reward"] for r in runs]
        accuracy = [r["accuracy"] for r in runs]
        results[strategy] = rewards
        print(
            f"{strategy:<12} {str(bootstrap_mean(rewards)):>26} "
            f"{statistics.mean(accuracy):>17.0%}"
        )

    print()
    for baseline in ("ucb", "thompson"):
        diff = paired_difference(results["contextual"], results[baseline])
        detected = "significant" if diff.excludes_zero else "not significant"
        print(f"contextual - {baseline:<9} {diff}  ({detected}, paired by seed)")


if __name__ == "__main__":
    main()
