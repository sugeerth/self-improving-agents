"""Tests for the execution harness — the part that meets a real model.

Every branch the Messages API can take is exercised here against a
scripted transport with the same wire shape: tool loops, parallel calls,
tool errors, refusals, pauses, truncation, API failures, budgets, and
context trimming.

Run:  python -m unittest discover -s tests -v
"""

import unittest

from graphagents import Agent, AgentGraph, GraphRuntime, SelfImprovementLoop, Task
from graphagents.agent import Message
from graphagents.harness import (
    Budget,
    HarnessEvent,
    Tool,
    ToolCallingBackend,
    Usage,
    make_tool,
    trim_history,
)
from graphagents.testing import (
    FakeClient,
    FakeUsage,
    parallel_tool_response,
    pause_response,
    refusal_response,
    text_response,
    tool_response,
    truncated_response,
)


def echo_tool(calls: list | None = None) -> Tool:
    def handler(payload: dict) -> str:
        if calls is not None:
            calls.append(payload)
        return f"echo:{payload.get('value')}"

    return make_tool("echo", "Echo a value", handler, value={"type": "string"})


def exploding_tool() -> Tool:
    def handler(payload: dict) -> str:
        raise RuntimeError("tool blew up")

    return make_tool("boom", "Always fails", handler, x={"type": "string"})


class TestToolLoop(unittest.TestCase):
    def test_plain_text_response_needs_one_request(self):
        client = FakeClient([text_response("the answer")])
        backend = ToolCallingBackend(client=client)
        message = backend.handle(Task("q", "code"), [])
        self.assertEqual(message.content, "the answer")
        self.assertFalse(message.metadata["failed"])
        self.assertEqual(client.call_count, 1)

    def test_tool_call_executes_and_loop_continues(self):
        calls: list = []
        client = FakeClient([
            tool_response("echo", {"value": "hi"}),
            text_response("done: echo:hi"),
        ])
        backend = ToolCallingBackend(tools=[echo_tool(calls)], client=client)
        message = backend.handle(Task("q"), [])

        self.assertEqual(calls, [{"value": "hi"}])
        self.assertEqual(message.content, "done: echo:hi")
        self.assertEqual(client.call_count, 2)
        self.assertEqual(message.metadata["tool_calls"], 1)

    def test_tools_are_advertised_in_the_request(self):
        client = FakeClient([text_response("ok")])
        ToolCallingBackend(tools=[echo_tool()], client=client).handle(Task("q"), [])
        specs = client.requests[0]["tools"]
        self.assertEqual(specs[0]["name"], "echo")
        self.assertIn("input_schema", specs[0])
        self.assertEqual(specs[0]["input_schema"]["required"], ["value"])

    def test_no_tools_key_when_agent_has_none(self):
        client = FakeClient([text_response("ok")])
        ToolCallingBackend(client=client).handle(Task("q"), [])
        self.assertNotIn("tools", client.requests[0])

    def test_parallel_tool_calls_return_in_a_single_user_turn(self):
        """Splitting results across turns trains the model out of parallel calls."""
        client = FakeClient([
            parallel_tool_response([("echo", {"value": "a"}), ("echo", {"value": "b"})]),
            text_response("both done"),
        ])
        backend = ToolCallingBackend(tools=[echo_tool()], client=client)
        backend.handle(Task("q"), [])

        turns = client.tool_result_turns()
        self.assertEqual(len(turns), 1)          # one user turn...
        self.assertEqual(len(turns[0]), 2)       # ...carrying both results

    def test_every_tool_use_gets_a_matching_result_id(self):
        client = FakeClient([
            parallel_tool_response([("echo", {"value": "a"}), ("echo", {"value": "b"})]),
            text_response("ok"),
        ])
        ToolCallingBackend(tools=[echo_tool()], client=client).handle(Task("q"), [])
        ids = {b["tool_use_id"] for b in client.tool_result_turns()[0]}
        self.assertEqual(ids, {"toolu_0", "toolu_1"})

    def test_iteration_cap_stops_a_tool_loop_that_never_ends(self):
        client = FakeClient(lambda kwargs, i: tool_response("echo", {"value": i}))
        backend = ToolCallingBackend(
            tools=[echo_tool()], client=client, max_iterations=4
        )
        message = backend.handle(Task("q"), [])
        self.assertEqual(client.call_count, 4)
        self.assertFalse(message.metadata["failed"])   # capped, not crashed


class TestFailureContainment(unittest.TestCase):
    def test_raising_tool_becomes_an_error_result_not_a_crash(self):
        client = FakeClient([
            tool_response("boom", {"x": "1"}),
            text_response("recovered"),
        ])
        backend = ToolCallingBackend(tools=[exploding_tool()], client=client)
        message = backend.handle(Task("q"), [])

        result = client.tool_result_turns()[0][0]
        self.assertTrue(result["is_error"])
        self.assertIn("tool blew up", result["content"])
        self.assertEqual(message.content, "recovered")   # model recovered
        self.assertFalse(message.metadata["failed"])

    def test_unknown_tool_is_reported_back_to_the_model(self):
        client = FakeClient([
            tool_response("nonexistent", {"x": 1}),
            text_response("ok"),
        ])
        ToolCallingBackend(tools=[echo_tool()], client=client).handle(Task("q"), [])
        result = client.tool_result_turns()[0][0]
        self.assertTrue(result["is_error"])
        self.assertIn("No such tool", result["content"])

    def test_api_exception_is_contained_and_flagged(self):
        client = FakeClient(raises=ConnectionError("network down"))
        backend = ToolCallingBackend(client=client)
        message = backend.handle(Task("q"), [])       # must not raise
        self.assertTrue(message.metadata["failed"])
        self.assertIn("ConnectionError", message.content)

    def test_refusal_is_handled_without_touching_content(self):
        client = FakeClient([refusal_response(category="cyber")])
        backend = ToolCallingBackend(client=client)
        message = backend.handle(Task("q"), [])
        self.assertTrue(message.metadata["failed"])
        self.assertIn("refused", message.content)
        self.assertIn("cyber", message.content)
        self.assertEqual(backend.last_stop_reason, "refusal")

    def test_pause_turn_resumes_rather_than_ending_the_run(self):
        client = FakeClient([pause_response("thinking"), text_response("finished")])
        backend = ToolCallingBackend(client=client)
        message = backend.handle(Task("q"), [])
        self.assertEqual(client.call_count, 2)
        self.assertIn("finished", message.content)

    def test_truncation_is_recorded(self):
        client = FakeClient([truncated_response("partial answer")])
        backend = ToolCallingBackend(client=client)
        message = backend.handle(Task("q"), [])
        self.assertEqual(message.metadata["stop_reason"], "max_tokens")
        self.assertIn("partial answer", message.content)

    def test_partial_text_survives_a_mid_loop_failure(self):
        client = FakeClient(
            [tool_response("echo", {"value": "x"}, preamble="here is my plan")],
            raises=None,
        )

        # Fail on the *second* request, after some text was produced.
        original = client.messages.create
        state = {"n": 0}

        def flaky(**kwargs):
            state["n"] += 1
            if state["n"] > 1:
                raise TimeoutError("upstream timeout")
            return original(**kwargs)

        client.messages.create = flaky
        backend = ToolCallingBackend(tools=[echo_tool()], client=client)
        message = backend.handle(Task("q"), [])
        self.assertTrue(message.metadata["failed"])
        self.assertIn("here is my plan", message.metadata["partial"])


class TestAccounting(unittest.TestCase):
    def test_usage_accumulates_across_a_tool_loop(self):
        client = FakeClient([
            tool_response("echo", {"value": "v"}),
            text_response("done", input_tokens=200, output_tokens=100),
        ])
        backend = ToolCallingBackend(tools=[echo_tool()], client=client)
        backend.handle(Task("q"), [])
        self.assertEqual(backend.usage.requests, 2)
        self.assertGreater(backend.usage.total_tokens, 0)
        self.assertEqual(backend.usage.tool_calls, 1)

    def test_cost_uses_the_model_price_table(self):
        usage = Usage()
        usage.add_response(FakeUsage(input_tokens=1_000_000, output_tokens=0),
                           "claude-opus-5")
        self.assertAlmostEqual(usage.cost, 5.0, places=6)     # $5 / MTok in
        usage = Usage()
        usage.add_response(FakeUsage(input_tokens=0, output_tokens=1_000_000),
                           "claude-opus-5")
        self.assertAlmostEqual(usage.cost, 25.0, places=6)    # $25 / MTok out

    def test_cache_reads_are_cheaper_than_fresh_input(self):
        cached, fresh = Usage(), Usage()
        cached.add_response(
            FakeUsage(input_tokens=0, output_tokens=0, cache_read_input_tokens=1_000_000),
            "claude-opus-5",
        )
        fresh.add_response(FakeUsage(input_tokens=1_000_000, output_tokens=0),
                           "claude-opus-5")
        self.assertLess(cached.cost, fresh.cost)
        self.assertAlmostEqual(cached.cost, fresh.cost * 0.1, places=6)

    def test_unknown_model_is_free_rather_than_wrong(self):
        usage = Usage()
        usage.add_response(FakeUsage(), "some-future-model")
        self.assertEqual(usage.cost, 0.0)
        self.assertGreater(usage.total_tokens, 0)   # tokens still counted

    def test_cost_per_call_reflects_only_the_latest_handle(self):
        client = FakeClient([text_response("a"), text_response("b")])
        backend = ToolCallingBackend(client=client)
        backend.handle(Task("q"), [])
        first = backend.cost_per_call
        backend.handle(Task("q"), [])
        self.assertAlmostEqual(backend.cost_per_call, first)   # per-call, not cumulative
        self.assertGreater(backend.usage.cost, first)          # cumulative keeps growing


class TestBudget(unittest.TestCase):
    def test_budget_stops_before_spending_more(self):
        client = FakeClient(lambda kwargs, i: tool_response("echo", {"value": i}))
        backend = ToolCallingBackend(
            tools=[echo_tool()], client=client,
            budget=Budget(max_tool_calls=3), max_iterations=50,
        )
        message = backend.handle(Task("q"), [])
        self.assertTrue(message.metadata["failed"])
        self.assertIn("budget exceeded", message.content)
        self.assertLessEqual(backend.usage.tool_calls, 4)

    def test_token_budget_enforced(self):
        client = FakeClient(lambda kwargs, i: tool_response("echo", {"value": i}))
        backend = ToolCallingBackend(
            tools=[echo_tool()], client=client,
            budget=Budget(max_tokens=400), max_iterations=50,
        )
        backend.handle(Task("q"), [])
        # 150 tokens per fake response; stops shortly after crossing 400.
        self.assertLess(backend.usage.total_tokens, 800)

    def test_no_budget_means_no_ceiling(self):
        client = FakeClient([text_response("ok")])
        backend = ToolCallingBackend(client=client)
        self.assertFalse(backend.handle(Task("q"), []).metadata["failed"])


class TestContextManagement(unittest.TestCase):
    def messages(self, count: int, size: int = 100) -> list[Message]:
        return [Message(sender=f"a{i}", content="x" * size) for i in range(count)]

    def test_short_history_is_untouched(self):
        history = self.messages(3, 10)
        self.assertEqual(len(trim_history(history, max_chars=10_000)), 3)

    def test_long_history_keeps_head_and_recent_tail(self):
        history = self.messages(40, 100)
        trimmed = trim_history(history, max_chars=1000, keep_first=1)
        self.assertLess(len(trimmed), 40)
        self.assertEqual(trimmed[0].sender, "a0")        # framing kept
        self.assertEqual(trimmed[-1].sender, "a39")      # latest state kept
        self.assertLessEqual(sum(len(m.content) for m in trimmed), 1000)

    def test_single_oversized_message_is_truncated_not_dropped(self):
        history = [Message(sender="a", content="y" * 50), Message(sender="b", content="z" * 5000)]
        trimmed = trim_history(history, max_chars=200, keep_first=1)
        self.assertTrue(any(m.metadata.get("truncated") for m in trimmed))

    def test_prompt_stays_bounded_for_a_long_run(self):
        client = FakeClient([text_response("ok")])
        backend = ToolCallingBackend(client=client, max_history_chars=500)
        backend.handle(Task("q"), self.messages(100, 200))
        prompt = client.requests[0]["messages"][0]["content"]
        self.assertLess(len(prompt), 2000)


class TestObservability(unittest.TestCase):
    def test_events_describe_the_whole_loop(self):
        events: list[HarnessEvent] = []
        client = FakeClient([
            tool_response("echo", {"value": "v"}),
            text_response("done"),
        ])
        backend = ToolCallingBackend(
            tools=[echo_tool()], client=client, on_event=events.append
        )
        backend.handle(Task("q"), [])
        kinds = [e.kind for e in events]
        self.assertEqual(kinds.count("request"), 2)
        self.assertIn("tool_call", kinds)
        self.assertIn("tool_result", kinds)
        self.assertTrue(str(events[0]).startswith("[request]"))

    def test_errors_are_emitted(self):
        events: list[HarnessEvent] = []
        backend = ToolCallingBackend(
            client=FakeClient(raises=ValueError("bad")), on_event=events.append
        )
        backend.handle(Task("q"), [])
        self.assertTrue(any(e.kind == "error" for e in events))


class TestHarnessMeetsTheGraph(unittest.TestCase):
    """The payoff: a broken agent is learned around, not crashed on."""

    def build(self, healthy_client, broken_client) -> AgentGraph:
        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))

        healthy = Agent("healthy", "worker")
        healthy.backend = ToolCallingBackend(client=healthy_client)
        healthy.backend.agent_name = "healthy"
        graph.add_agent(healthy)

        broken = Agent("broken", "worker")
        broken.backend = ToolCallingBackend(client=broken_client)
        broken.backend.agent_name = "broken"
        graph.add_agent(broken)

        graph.add_agent(Agent("sink", "synth", is_terminal=True))
        for name in ("healthy", "broken"):
            graph.add_edge("entry", name)
            graph.add_edge(name, "sink")
        return graph

    def test_graph_routes_away_from_a_failing_agent(self):
        graph = self.build(
            healthy_client=FakeClient([text_response("good answer")]),
            broken_client=FakeClient(raises=ConnectionError("always down")),
        )

        def evaluator(trace):
            # Failure is just low reward — no special-casing needed.
            if any(m.metadata.get("failed") for m in trace.messages):
                return 0.0
            return 1.0

        runtime = GraphRuntime(graph, strategy="ucb", max_hops=3, seed=0)
        loop = SelfImprovementLoop(
            runtime, evaluator, mode="ema", learning_rate=0.5,
            rewire_probability=0.0, prune_min_visits=999, seed=0,
        )
        history = loop.train([Task("t", "code")] * 6, epochs=10, verbose=False)

        self.assertGreater(
            graph.edges[("entry", "healthy")].weight_for("code"),
            graph.edges[("entry", "broken")].weight_for("code"),
        )
        self.assertGreater(history[-1].mean_reward, 0.8)   # recovered

    def test_a_failing_agent_never_breaks_the_run(self):
        graph = self.build(
            healthy_client=FakeClient([text_response("ok")]),
            broken_client=FakeClient(raises=RuntimeError("boom")),
        )
        runtime = GraphRuntime(graph, max_hops=3, fanout=2, seed=0)
        trace = runtime.run(Task("t", "code"))            # must not raise
        self.assertEqual(trace.path[-1], "sink")

    def test_real_cost_flows_into_the_trace(self):
        client = FakeClient([text_response("ok", input_tokens=1_000_000)])
        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        worker = Agent("worker", "w")
        worker.backend = ToolCallingBackend(client=client, model="claude-opus-5")
        graph.add_agent(worker)
        graph.add_agent(Agent("sink", "s", is_terminal=True))
        graph.add_edge("entry", "worker")
        graph.add_edge("worker", "sink")

        trace = GraphRuntime(graph, max_hops=3, seed=0).run(Task("t"))
        self.assertGreater(trace.cost, 4.0)   # ~$5 of input tokens, measured


if __name__ == "__main__":
    unittest.main()
