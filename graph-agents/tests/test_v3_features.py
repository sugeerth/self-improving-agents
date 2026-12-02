"""Tests for v0.3 features: UCB routing, parallel fan-out, cost accounting,
reward shaping, plasticity, tournaments, and the richer report.

Run:  python -m unittest discover -s tests -v
"""

import time
import unittest

from graphagents import (
    Agent,
    AgentGraph,
    GraphRuntime,
    MockBackend,
    SelfImprovementLoop,
    Task,
    Tournament,
    cost_penalized,
    length_penalized,
    render_html,
)
from graphagents.improvement import EpochStats


def diamond_graph(cost_left: float = 0.0, cost_right: float = 0.0) -> AgentGraph:
    graph = AgentGraph()
    graph.add_agent(Agent("entry", "router", is_entry=True))
    graph.add_agent(Agent(
        "left", "worker", backend=MockBackend({"code": 0.9}, cost_per_call=cost_left)
    ))
    graph.add_agent(Agent(
        "right", "worker", backend=MockBackend({"code": 0.5}, cost_per_call=cost_right)
    ))
    graph.add_agent(Agent("sink", "synthesizer", is_terminal=True))
    graph.add_edge("entry", "left")
    graph.add_edge("entry", "right")
    graph.add_edge("left", "sink")
    graph.add_edge("right", "sink")
    return graph


class TestUCBRouting(unittest.TestCase):
    def test_invalid_strategy_rejected(self):
        with self.assertRaises(ValueError):
            GraphRuntime(diamond_graph(), strategy="epsilon-greedy")

    def test_ucb_prefers_unvisited_edges_first(self):
        graph = diamond_graph()
        graph.edges[("entry", "left")].weight = 0.6
        graph.edges[("entry", "left")].visits = 50
        graph.edges[("entry", "right")].weight = 0.55
        graph.edges[("entry", "right")].visits = 0
        runtime = GraphRuntime(graph, strategy="ucb", ucb_c=0.6, pagerank_bias=0.0, seed=0)
        trace = runtime.run(Task("go", "code"))
        # Optimism: barely-worse but unexplored edge wins the first pick.
        self.assertIn("right", trace.path)

    def test_ucb_exploits_after_enough_visits(self):
        graph = diamond_graph()
        graph.edges[("entry", "left")].weight = 0.9
        graph.edges[("entry", "left")].by_type["code"] = 0.9
        graph.edges[("entry", "left")].visits = 40
        graph.edges[("entry", "right")].weight = 0.2
        graph.edges[("entry", "right")].by_type["code"] = 0.2
        graph.edges[("entry", "right")].visits = 40
        runtime = GraphRuntime(graph, strategy="ucb", ucb_c=0.3, pagerank_bias=0.0, seed=0)
        trace = runtime.run(Task("go", "code"))
        self.assertIn("left", trace.path)
        self.assertNotIn("right", trace.path)

    def test_ucb_learning_recovers_from_drift(self):
        """The drift experiment in miniature: UCB re-routes after the world flips."""
        graph = diamond_graph()

        def evaluator(trace):
            skills = [
                graph.agents[n].backend.skill_for("code")
                for n in trace.path if n in ("left", "right")
            ]
            return sum(skills) / len(skills) if skills else 0.0

        runtime = GraphRuntime(graph, strategy="ucb", ucb_c=0.5, seed=1)
        loop = SelfImprovementLoop(
            runtime, evaluator, mode="advantage", learning_rate=0.4,
            rewire_probability=0.0, prune_min_visits=999, seed=1,
        )
        tasks = [Task("t", "code")] * 8
        for epoch in range(8):
            loop.run_epoch(tasks, epoch=epoch)
        # Flip the world.
        graph.agents["left"].backend.skills["code"] = 0.1
        graph.agents["right"].backend.skills["code"] = 0.9
        for epoch in range(8, 20):
            stats = loop.run_epoch(tasks, epoch=epoch)
        self.assertGreater(stats.mean_reward, 0.7)  # re-routed to 'right'


class TestParallelFanout(unittest.TestCase):
    def test_parallel_frontier_runs_concurrently(self):
        class SlowBackend(MockBackend):
            def complete(self, system_prompt, task, history):
                time.sleep(0.15)
                return super().complete(system_prompt, task, history)

        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        for name in ("w1", "w2", "w3"):
            graph.add_agent(Agent(name, "worker", backend=SlowBackend()))
            graph.add_edge("entry", name)
        graph.add_agent(Agent("sink", "synth", is_terminal=True))
        for name in ("w1", "w2", "w3"):
            graph.add_edge(name, "sink")

        runtime = GraphRuntime(graph, fanout=3, parallel=True, seed=0)
        start = time.perf_counter()
        trace = runtime.run(Task("go", "code"))
        elapsed = time.perf_counter() - start
        self.assertEqual({"w1", "w2", "w3"} & set(trace.path), {"w1", "w2", "w3"})
        # 3 slow agents sequentially would be >= 0.45s; parallel ~0.15s.
        self.assertLess(elapsed, 0.40)

    def test_frontier_agents_see_snapshot_history(self):
        """Parallel semantics: frontier agents don't see each other's output."""
        seen_lengths = []

        class RecordingBackend(MockBackend):
            def complete(self, system_prompt, task, history):
                seen_lengths.append(len(history))
                return super().complete(system_prompt, task, history)

        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        for name in ("a", "b"):
            graph.add_agent(Agent(name, "worker", backend=RecordingBackend()))
            graph.add_edge("entry", name)
        graph.add_agent(Agent("sink", "synth", is_terminal=True))
        graph.add_edge("a", "sink")
        graph.add_edge("b", "sink")

        GraphRuntime(graph, fanout=2, seed=0).run(Task("go"))
        # Both frontier workers see exactly 1 message (entry's) — not each
        # other's output, proving snapshot semantics.
        self.assertEqual(sorted(seen_lengths)[:2], [1, 1])


class TestCostAwareness(unittest.TestCase):
    def test_trace_accumulates_cost(self):
        graph = diamond_graph(cost_left=2.0, cost_right=0.5)
        runtime = GraphRuntime(graph, seed=0)
        trace = runtime.run(Task("go", "code"))
        expected = sum(
            graph.agents[n].backend.cost_per_call for n in trace.path
        )
        self.assertAlmostEqual(trace.cost, expected)

    def test_cost_penalty_flips_route_preference(self):
        """Equal quality, unequal cost: the graph learns the cheap route."""
        graph = diamond_graph(cost_left=5.0, cost_right=0.0)
        graph.agents["right"].backend.skills["code"] = 0.9  # same quality as left

        base = lambda trace: 0.9 if ("left" in trace.path or "right" in trace.path) else 0.0
        evaluator = cost_penalized(base, weight=0.08)

        runtime = GraphRuntime(graph, strategy="ucb", ucb_c=0.4, seed=3)
        loop = SelfImprovementLoop(
            runtime, evaluator, mode="advantage", learning_rate=0.4,
            rewire_probability=0.0, prune_min_visits=999, seed=3,
        )
        loop.train([Task("t", "code")] * 8, epochs=12, verbose=False)
        cheap = graph.edges[("entry", "right")].weight_for("code")
        pricey = graph.edges[("entry", "left")].weight_for("code")
        self.assertGreater(cheap, pricey)

    def test_length_penalty_clips(self):
        trace_like = type("T", (), {"path": ["a", "b", "c"], "cost": 0.0})()
        self.assertAlmostEqual(length_penalized(lambda t: 0.5, 0.1)(trace_like), 0.3)
        self.assertEqual(length_penalized(lambda t: 0.0, 0.1)(trace_like), 0.0)


class TestPlasticity(unittest.TestCase):
    def test_forgetting_decays_toward_prior(self):
        graph = diamond_graph()
        graph.edges[("entry", "left")].weight = 1.0
        graph.edges[("entry", "left")].by_type["code"] = 1.0
        graph.edges[("entry", "left")].visits = 100
        runtime = GraphRuntime(graph, seed=0)
        loop = SelfImprovementLoop(
            runtime, lambda t: 0.5, plasticity=0.5, rewire_probability=0.0, seed=0
        )
        loop._forget()
        stats = graph.edges[("entry", "left")]
        self.assertAlmostEqual(stats.weight, 0.75)
        self.assertAlmostEqual(stats.by_type["code"], 0.75)
        self.assertEqual(stats.visits, 50)


class TestTournament(unittest.TestCase):
    def test_tournament_returns_trained_winner(self):
        def factory():
            return diamond_graph()

        def evaluator_factory(graph):
            def evaluate(trace):
                skills = [
                    graph.agents[n].backend.skill_for("code")
                    for n in trace.path if n in ("left", "right")
                ]
                return sum(skills) / len(skills) if skills else 0.0
            return evaluate

        tournament = Tournament(
            graph_factory=factory,
            evaluator_factory=evaluator_factory,
            tasks=[Task("t", "code")] * 6,
            param_space={"learning_rate": (0.2, 0.5), "ucb_c": (0.2, 0.8)},
            population=4,
            epochs_per_generation=3,
            strategy="ucb",
            seed=0,
        )
        result = tournament.run(generations=3, verbose=False)
        self.assertGreater(result.best.score, 0.6)
        self.assertEqual(len(result.generations), 3)
        # Winner carries a usable learned state.
        self.assertIsNotNone(result.best.state)
        fresh = factory()
        from graphagents import apply_state
        self.assertEqual(apply_state(fresh, result.best.state), len(fresh.edges))

    def test_rejects_unknown_params_and_tiny_population(self):
        kwargs = dict(
            graph_factory=diamond_graph,
            evaluator_factory=lambda g: (lambda t: 0.5),
            tasks=[Task("t")],
        )
        with self.assertRaises(ValueError):
            Tournament(param_space={"bogus": (0, 1)}, **kwargs)
        with self.assertRaises(ValueError):
            Tournament(param_space={"ucb_c": (0, 1)}, population=1, **kwargs)


class TestReportExtras(unittest.TestCase):
    def test_report_includes_edge_history_and_routes(self):
        import tempfile
        from pathlib import Path

        graph = diamond_graph()
        history = [EpochStats(epoch=0, mean_reward=0.4, best_reward=0.6, edges=4)]
        edge_history = [
            {("entry", "left"): 0.5, ("entry", "right"): 0.5},
            {("entry", "left"): 0.8, ("entry", "right"): 0.3},
        ]
        routes = {"code": ["entry", "left", "sink"]}
        with tempfile.TemporaryDirectory() as tmp:
            out = render_html(
                graph, history, Path(tmp) / "r.html",
                edge_history=edge_history, routes=routes,
            )
            text = out.read_text()
        self.assertIn("Edge weights over time", text)
        self.assertIn("Learned routes", text)
        self.assertIn("entry → left → sink", text)


if __name__ == "__main__":
    unittest.main()
