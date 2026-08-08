"""Graph agents backed by real Claude models.

Same graph mechanics as examples/demo.py, but agents call the Anthropic API
and a critic agent scores the final output to drive the improvement loop.

Requires:  pip install anthropic  and ANTHROPIC_API_KEY in the environment.
Run:       python -m examples.claude_demo
"""

from __future__ import annotations

import anthropic

from graphagents import Agent, AgentGraph, GraphRuntime, SelfImprovementLoop, Task
from graphagents.backends import AnthropicBackend
from graphagents.runtime import RunTrace

MODEL = "claude-opus-5"


def build_graph() -> AgentGraph:
    graph = AgentGraph()
    backend = lambda: AnthropicBackend(model=MODEL)  # noqa: E731

    graph.add_agent(Agent(
        "planner", "planning agent",
        "You are a planner. Break the task into a short, concrete plan (3 bullets max).",
        backend=backend(), is_entry=True,
    ))
    graph.add_agent(Agent(
        "engineer", "software engineer",
        "You are a senior engineer. Produce working, minimal code for the task.",
        backend=backend(),
    ))
    graph.add_agent(Agent(
        "researcher", "researcher",
        "You are a researcher. Provide key facts, prior art, and references relevant to the task.",
        backend=backend(),
    ))
    graph.add_agent(Agent(
        "reviewer", "critical reviewer",
        "You are a reviewer. Point out flaws in prior contributions and fix them.",
        backend=backend(),
    ))
    graph.add_agent(Agent(
        "synthesizer", "final synthesizer",
        "You are the synthesizer. Merge all prior contributions into one polished final answer.",
        backend=backend(), is_terminal=True,
    ))

    for worker in ("engineer", "researcher"):
        graph.add_edge("planner", worker)
        graph.add_edge(worker, "reviewer")
        graph.add_edge(worker, "synthesizer")
    graph.add_edge("reviewer", "synthesizer")
    return graph


def make_critic() -> "callable":
    client = anthropic.Anthropic()

    def evaluate(trace: RunTrace) -> float:
        response = client.messages.create(
            model=MODEL,
            max_tokens=64,
            system=(
                "You are a strict evaluator. Score how well the answer solves the task. "
                "Reply with only a number between 0.0 and 1.0."
            ),
            messages=[{
                "role": "user",
                "content": f"Task: {trace.task.prompt}\n\nAnswer:\n{trace.final_output}",
            }],
        )
        text = next((b.text for b in response.content if b.type == "text"), "0")
        try:
            return max(0.0, min(1.0, float(text.strip().split()[0])))
        except ValueError:
            return 0.0

    return evaluate


def main() -> None:
    graph = build_graph()
    runtime = GraphRuntime(graph, max_hops=4, temperature=0.3, seed=0)
    loop = SelfImprovementLoop(runtime, evaluator=make_critic(), seed=0)

    tasks = [
        Task("Write a Python function that merges overlapping intervals.", "code"),
        Task("Summarize the key ideas behind PageRank in five sentences.", "research"),
    ]
    loop.train(tasks, epochs=3)
    print()
    print(graph.analytics_report())


if __name__ == "__main__":
    main()
