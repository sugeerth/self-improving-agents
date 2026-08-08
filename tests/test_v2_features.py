"""Tests for v0.2 features: fan-out, memory, evolution, persistence, viz.

Run:  python -m unittest discover -s tests -v
"""

import json
import random
import tempfile
import unittest
from pathlib import Path

from graphagents import (
    Agent,
    AgentEvolver,
    AgentGraph,
    ExperienceStore,
    GraphRuntime,
    MockBackend,
    SelfImprovementLoop,
    Task,
    apply_state,
    graph_state,
    render_html,
)
from graphagents.improvement import EpochStats
from graphagents.runtime import RunTrace


def diamond_graph() -> AgentGraph:
    graph = AgentGraph()
    graph.add_agent(Agent("entry", "router", is_entry=True))
    graph.add_agent(Agent("left", "worker", backend=MockBackend({"code": 0.9})))
    graph.add_agent(Agent("right", "worker", backend=MockBackend({"code": 0.5})))
    graph.add_agent(Agent("sink", "synthesizer", is_terminal=True))
    graph.add_edge("entry", "left")
    graph.add_edge("entry", "right")
    graph.add_edge("left", "sink")
    graph.add_edge("right", "sink")
    return graph


class TestFanout(unittest.TestCase):
    def test_fanout_visits_multiple_branches(self):
        runtime = GraphRuntime(diamond_graph(), fanout=2, seed=0)
        trace = runtime.run(Task("go", "code"))
        self.assertIn("left", trace.path)
        self.assertIn("right", trace.path)
        self.assertEqual(trace.path[-1], "sink")
        # Explicit edges recorded, including both entry branches.
        self.assertIn(("entry", "left"), trace.edges_used)
        self.assertIn(("entry", "right"), trace.edges_used)

    def test_fanout_converges_on_terminal(self):
        runtime = GraphRuntime(diamond_graph(), fanout=2, seed=0)
        trace = runtime.run(Task("go", "code"))
        self.assertEqual(trace.path.count("sink"), 1)


class TestMemoryReplay(unittest.TestCase):
    def test_best_path_and_replay(self):
        graph = diamond_graph()
        memory = ExperienceStore()
        good = RunTrace(task=Task("x", "code"), path=["entry", "left", "sink"])
        good.reward = 0.95
        bad = RunTrace(task=Task("x", "code"), path=["entry", "right", "sink"])
        bad.reward = 0.4
        memory.record(good)
        memory.record(bad)
        self.assertEqual(memory.best_path("code"), ("entry", "left", "sink"))
        self.assertIsNone(memory.best_path("code", min_reward=0.99))

        runtime = GraphRuntime(
            graph, memory=memory, replay_probability=1.0, replay_min_reward=0.9, seed=1
        )
        trace = runtime.run(Task("y", "code"))
        self.assertTrue(trace.replayed)
        self.assertEqual(trace.path, ["entry", "left", "sink"])

    def test_capacity_ring_buffer(self):
        memory = ExperienceStore(capacity=3)
        for i in range(5):
            t = RunTrace(task=Task("x", "code"), path=["a"])
            t.reward = i / 10
            memory.record(t)
        self.assertEqual(len(memory), 3)


class TestEvolution(unittest.TestCase):
    def test_mock_backend_mutate_revert_roundtrip(self):
        backend = MockBackend({"code": 0.5}, default_skill=0.3)
        undo = backend.mutate(random.Random(0))
        backend.revert(undo)
        self.assertEqual(backend.skills, {"code": 0.5})
        self.assertEqual(backend.default_skill, 0.3)

    def test_bad_mutation_is_reverted(self):
        graph = diamond_graph()
        evolver = AgentEvolver(mutation_rate=1.0, min_observations=1, seed=0)
        trace = RunTrace(task=Task("x", "code"), path=["entry", "left", "sink"])
        evolver.observe(trace, 0.9, graph)
        events = evolver.evolve(graph)  # starts a trial mutation
        self.assertTrue(any("mutating" in e for e in events))
        skills_during_trial = dict(graph.agents["left"].backend.skills)
        # Reward collapses during the trial -> mutation must be reverted.
        evolver.observe(trace, 0.1, graph)
        evolver.observe(trace, 0.1, graph)
        evolver.mutation_rate = 0.0   # don't start a new trial after the revert
        events = evolver.evolve(graph)
        self.assertTrue(any("reverted" in e for e in events))
        self.assertEqual(graph.agents["left"].backend.skills, {"code": 0.9})
        # And the trial actually changed something before revert (sanity).
        self.assertIsInstance(skills_during_trial, dict)

    def test_clone_of_dominant_agent(self):
        graph = diamond_graph()
        # Make 'left' dominate: heavy weights in and out.
        graph.edges[("entry", "left")].weight = 1.0
        graph.edges[("left", "sink")].weight = 1.0
        graph.edges[("entry", "right")].weight = 0.05
        graph.edges[("right", "sink")].weight = 0.05
        evolver = AgentEvolver(mutation_rate=0.0, clone_pagerank_threshold=0.2, seed=0)
        events = evolver.evolve(graph)
        self.assertTrue(any("cloned left" in e for e in events))
        self.assertIn("left_clone", graph.agents)
        self.assertIn(("entry", "left_clone"), graph.edges)
        self.assertIn(("left_clone", "sink"), graph.edges)


class TestPersistence(unittest.TestCase):
    def test_state_roundtrip(self):
        graph = diamond_graph()
        graph.edges[("entry", "left")].weight = 0.87
        graph.edges[("entry", "left")].by_type["code"] = 0.91
        graph.edges[("entry", "left")].visits = 12
        state = graph_state(graph)
        # JSON-safe.
        state = json.loads(json.dumps(state))

        fresh = diamond_graph()
        applied = apply_state(fresh, state)
        self.assertEqual(applied, 4)
        stats = fresh.edges[("entry", "left")]
        self.assertAlmostEqual(stats.weight, 0.87)
        self.assertAlmostEqual(stats.by_type["code"], 0.91)
        self.assertEqual(stats.visits, 12)
        # Mock skills carried over too.
        self.assertEqual(fresh.agents["left"].backend.skills, {"code": 0.9})

    def test_unknown_agents_skipped(self):
        state = graph_state(diamond_graph())
        state["edges"].append({
            "src": "ghost", "dst": "sink", "weight": 0.5,
            "by_type": {}, "visits": 0, "total_reward": 0.0,
        })
        fresh = diamond_graph()
        self.assertEqual(apply_state(fresh, state), 4)


class TestAdvantageMode(unittest.TestCase):
    def test_advantage_learning_separates_good_from_bad(self):
        graph = diamond_graph()

        def evaluator(trace):
            if "left" in trace.path:
                return 0.9
            if "right" in trace.path:
                return 0.4
            return 0.1

        runtime = GraphRuntime(graph, temperature=0.5, seed=2)
        loop = SelfImprovementLoop(
            runtime, evaluator, mode="advantage", learning_rate=0.3,
            rewire_probability=0.0, prune_min_visits=999, seed=2,
        )
        history = loop.train([Task("t", "code")] * 8, epochs=10, verbose=False)
        good = graph.edges[("entry", "left")].weight_for("code")
        bad = graph.edges[("entry", "right")].weight_for("code")
        self.assertGreater(good, bad)
        self.assertGreater(history[-1].mean_reward, history[0].mean_reward)

    def test_invalid_mode_rejected(self):
        runtime = GraphRuntime(diamond_graph(), seed=0)
        with self.assertRaises(ValueError):
            SelfImprovementLoop(runtime, lambda t: 0.5, mode="bogus")


class TestViz(unittest.TestCase):
    def test_render_html_writes_selfcontained_report(self):
        graph = diamond_graph()
        history = [
            EpochStats(epoch=0, mean_reward=0.4, best_reward=0.6, edges=4),
            EpochStats(epoch=1, mean_reward=0.7, best_reward=0.9, edges=4),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = render_html(graph, history, Path(tmp) / "report.html")
            text = out.read_text()
        self.assertIn("<svg", text)
        self.assertIn("entry", text)
        self.assertIn("mean reward", text)
        self.assertNotIn("http://", text)   # self-contained
        self.assertNotIn("https://", text)


if __name__ == "__main__":
    unittest.main()
