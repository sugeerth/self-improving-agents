"""The harness, end to end: tools, failures, budgets, and real accounting.

Three things this shows that the routing examples cannot:

1. **Agents actually use tools.** A calculator agent runs a real tool-use
   loop — model asks for a tool, the tool runs, the result goes back, the
   model answers.
2. **Failure is just low reward.** One agent's API is down. The harness
   contains the error instead of crashing the run, marks the message
   `failed`, and the learning loop routes around it *without any
   failure-handling code in the graph layer* — robustness and learning
   are the same mechanism.
3. **Money is measured, not guessed.** Cost comes from `usage` and the
   model price table, so a cost-penalized reward optimizes real spend.

Runs offline against a scripted transport by default, so it is CI-safe.
Set ANTHROPIC_API_KEY and pass --live to run the identical code path
against Claude.

Run:  python -m examples.harness_demo [--live]
"""

from __future__ import annotations

import os
import sys

from graphagents import (
    Agent,
    AgentGraph,
    Budget,
    GraphRuntime,
    HarnessEvent,
    SelfImprovementLoop,
    Task,
    ToolCallingBackend,
    make_tool,
)
from graphagents.testing import FakeClient, text_response, tool_response


# --------------------------------------------------------------------------
# A real tool
# --------------------------------------------------------------------------

TOOL_CALLS: list[dict] = []


def calculate(payload: dict) -> str:
    """Evaluate a simple arithmetic expression (digits and operators only)."""
    TOOL_CALLS.append(payload)
    expression = str(payload.get("expression", ""))
    if not set(expression) <= set("0123456789+-*/(). "):
        raise ValueError(f"unsafe expression: {expression!r}")
    return str(eval(expression, {"__builtins__": {}}, {}))   # noqa: S307 - filtered above


CALCULATOR = make_tool(
    "calculate",
    "Evaluate an arithmetic expression, e.g. '38 * 47'.",
    calculate,
    expression={"type": "string", "description": "The arithmetic to evaluate"},
)


# --------------------------------------------------------------------------
# Scripted transports (offline mode)
# --------------------------------------------------------------------------

def working_client() -> FakeClient:
    """Model asks for the tool, then answers using its result."""
    def script(kwargs, index):
        if index == 0:
            return tool_response(
                "calculate", {"expression": "38 * 47"},
                preamble="I'll compute that.",
            )
        return text_response("38 * 47 = 1786", input_tokens=800, output_tokens=120)
    return FakeClient(script)


def broken_client() -> FakeClient:
    return FakeClient(raises=ConnectionError("upstream API unavailable"))


# --------------------------------------------------------------------------
# Demo 1 — the tool loop
# --------------------------------------------------------------------------

def demo_tool_loop(live: bool) -> None:
    print("=" * 68)
    print("1. TOOL USE — the agent calls a tool and uses the result")
    print("=" * 68)

    events: list[HarnessEvent] = []
    backend = ToolCallingBackend(
        tools=[CALCULATOR],
        client=None if live else working_client(),
        system_prompt="You are a careful analyst. Use the calculate tool for arithmetic.",
        max_tokens=2000,
        on_event=events.append,
    )
    agent = Agent("analyst", "numerical analyst")
    agent.backend = backend

    message = agent.handle(Task("What is 38 * 47?", "analysis"), [])

    for event in events:
        print(f"   {event}")
    print(f"\n   tool invoked with: {TOOL_CALLS}")
    print(f"   answer: {message.content}")
    print(f"   failed: {message.metadata['failed']}   "
          f"tokens: {message.metadata['tokens']}   "
          f"cost: ${message.metadata['cost']:.4f}")


# --------------------------------------------------------------------------
# Demo 2 — a broken agent becomes low reward
# --------------------------------------------------------------------------

def demo_failure_containment(live: bool) -> None:
    print()
    print("=" * 68)
    print("2. FAILURE CONTAINMENT — the graph learns around a broken agent")
    print("=" * 68)

    graph = AgentGraph()
    graph.add_agent(Agent("dispatcher", "router", is_entry=True))

    healthy = Agent("healthy_agent", "worker")
    healthy.backend = ToolCallingBackend(
        client=None if live else FakeClient([text_response("a solid answer")]),
        max_tokens=1000,
    )
    graph.add_agent(healthy)

    broken = Agent("broken_agent", "worker")
    broken.backend = ToolCallingBackend(client=broken_client(), max_tokens=1000)
    graph.add_agent(broken)

    graph.add_agent(Agent("publisher", "formatter", is_terminal=True))
    for name in ("healthy_agent", "broken_agent"):
        graph.add_edge("dispatcher", name)
        graph.add_edge(name, "publisher")

    def evaluator(trace) -> float:
        # No failure-handling logic — a failed message is simply worth 0.
        if any(m.metadata.get("failed") for m in trace.messages):
            return 0.0
        return 1.0

    runtime = GraphRuntime(graph, strategy="ucb", max_hops=3, seed=0)
    loop = SelfImprovementLoop(
        runtime, evaluator, mode="ema", learning_rate=0.5,
        rewire_probability=0.0, prune_min_visits=999, seed=0,
    )

    # Count how often the graph actually sent work to the broken agent.
    epochs, per_epoch = 10, 6
    selections: list[int] = []
    for epoch in range(epochs):
        before = graph.edges[("dispatcher", "broken_agent")].visits
        loop.run_epoch([Task("do the work", "code")] * per_epoch, epoch=epoch)
        selections.append(graph.edges[("dispatcher", "broken_agent")].visits - before)

    total_runs = epochs * per_epoch
    touched = sum(selections)
    last_touch = max((i for i, n in enumerate(selections) if n), default=None)
    healthy_w = graph.edges[("dispatcher", "healthy_agent")].weight_for("code")
    broken_w = graph.edges[("dispatcher", "broken_agent")].weight_for("code")

    print(f"   {total_runs} runs; the broken agent was chosen {touched} time(s)"
          f"{f', last at epoch {last_touch}' if last_touch is not None else ''}")
    print(f"   per-epoch selections of the broken agent: {selections}")
    print(f"   learned weight -> healthy_agent: {healthy_w:.2f}")
    print(f"   learned weight -> broken_agent:  {broken_w:.2f}")
    print("   Nothing crashed. UCB probed the failing agent, was burned once,")
    print("   and never went back — ordinary learning doing outage handling.")


# --------------------------------------------------------------------------
# Demo 3 — budgets stop runaway spend
# --------------------------------------------------------------------------

def demo_budget() -> None:
    print()
    print("=" * 68)
    print("3. BUDGETS — a runaway tool loop is stopped before it spends more")
    print("=" * 68)

    # A model that would call the tool forever.
    endless = FakeClient(lambda kwargs, i: tool_response("calculate", {"expression": f"{i}+1"}))
    backend = ToolCallingBackend(
        tools=[CALCULATOR],
        client=endless,
        budget=Budget(max_tool_calls=5),
        max_iterations=100,
        max_tokens=1000,
    )
    agent = Agent("spendthrift", "worker")
    agent.backend = backend
    message = agent.handle(Task("count forever", "code"), [])

    print(f"   stopped after {backend.usage.tool_calls} tool calls "
          f"({backend.usage.requests} requests)")
    print(f"   result: {message.content}")
    print(f"   failed flag set: {message.metadata['failed']}")


def main() -> None:
    live = "--live" in sys.argv
    if live and not os.environ.get("ANTHROPIC_API_KEY"):
        print("--live requires ANTHROPIC_API_KEY; falling back to the scripted transport.\n")
        live = False
    mode = "LIVE (real Claude API)" if live else "offline (scripted transport)"
    print(f"Harness demo — {mode}\n")

    demo_tool_loop(live)
    demo_failure_containment(live)
    demo_budget()

    print()
    print("Same code path in both modes: only the injected client differs.")


if __name__ == "__main__":
    main()
