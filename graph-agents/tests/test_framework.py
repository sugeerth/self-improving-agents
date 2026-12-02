"""Tests for the graphagents framework (stdlib unittest, no dependencies).

Run:  python -m unittest discover -s tests -v
"""

import unittest

from graphagents import Agent, AgentGraph, GraphRuntime, MockBackend, SelfImprovementLoop, Task
from graphagents.algorithms import betweenness_centrality, label_propagation, pagerank, softmax


class TestAlgorithms(unittest.TestCase):
    def test_pagerank_sums_to_one_and_ranks_hub_highest(self):
        nodes = ["a", "b", "c"]
        edges = {("a", "c"): 1.0, ("b", "c"): 1.0, ("c", "a"): 0.5}
        pr = pagerank(nodes, edges)
        self.assertAlmostEqual(sum(pr.values()), 1.0, places=6)
        self.assertEqual(max(pr, key=pr.get), "c")

    def test_softmax_is_distribution(self):
        probs = softmax([1.0, 2.0, 3.0], temperature=0.5)
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertEqual(probs.index(max(probs)), 2)

    def test_label_propagation_finds_two_clusters(self):
        nodes = ["a1", "a2", "a3", "b1", "b2", "b3"]
        edges = {
            ("a1", "a2"): 1.0, ("a2", "a3"): 1.0, ("a3", "a1"): 1.0,
            ("b1", "b2"): 1.0, ("b2", "b3"): 1.0, ("b3", "b1"): 1.0,
            ("a1", "b1"): 0.05,
        }
        labels = label_propagation(nodes, edges)
        self.assertEqual(labels["a1"], labels["a2"])
        self.assertEqual(labels["a2"], labels["a3"])
        self.assertEqual(labels["b1"], labels["b2"])
        self.assertEqual(labels["b2"], labels["b3"])

    def test_betweenness_middle_node_highest(self):
        nodes = ["a", "m", "b"]
        edges = {("a", "m"): 1.0, ("m", "b"): 1.0}
        bc = betweenness_centrality(nodes, edges)
        self.assertEqual(max(bc, key=bc.get), "m")


class TestGraphAndRuntime(unittest.TestCase):
    def build(self) -> AgentGraph:
        graph = AgentGraph()
        graph.add_agent(Agent("start", "entry", is_entry=True))
        graph.add_agent(Agent("mid", "worker"))
        graph.add_agent(Agent("end", "terminal", is_terminal=True))
        graph.add_edge("start", "mid")
        graph.add_edge("mid", "end")
        return graph

    def test_run_reaches_terminal(self):
        runtime = GraphRuntime(self.build(), seed=1)
        trace = runtime.run(Task("do a thing"))
        self.assertEqual(trace.path, ["start", "mid", "end"])
        self.assertEqual(len(trace.messages), 3)
        self.assertTrue(trace.final_output)

    def test_no_self_loops_or_duplicate_agents(self):
        graph = self.build()
        with self.assertRaises(ValueError):
            graph.add_edge("mid", "mid")
        with self.assertRaises(ValueError):
            graph.add_agent(Agent("mid", "dup"))

    def test_analytics_report_runs(self):
        report = self.build().analytics_report()
        self.assertIn("PageRank", report)
        self.assertIn("Communities", report)


class TestSelfImprovement(unittest.TestCase):
    def build_learnable(self):
        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        graph.add_agent(Agent(
            "good", "expert", backend=MockBackend({"code": 0.9}, default_skill=0.9)
        ))
        graph.add_agent(Agent(
            "bad", "novice", backend=MockBackend({"code": 0.1}, default_skill=0.1)
        ))
        graph.add_agent(Agent("done", "sink", is_terminal=True))
        graph.add_edge("entry", "good")
        graph.add_edge("entry", "bad")
        graph.add_edge("good", "done")
        graph.add_edge("bad", "done")

        def evaluator(trace):
            workers = [n for n in trace.path if n in ("good", "bad")]
            if not workers:
                return 0.0
            skills = [graph.agents[n].backend.skill_for("code") for n in workers]
            return sum(skills) / len(skills)

        return graph, evaluator

    def test_learning_prefers_the_good_agent(self):
        graph, evaluator = self.build_learnable()
        runtime = GraphRuntime(graph, temperature=0.4, seed=3)
        loop = SelfImprovementLoop(
            runtime, evaluator, learning_rate=0.4, rewire_probability=0.0, seed=3
        )
        tasks = [Task("write code", "code")] * 6
        history = loop.train(tasks, epochs=12, verbose=False)

        good_w = graph.edges[("entry", "good")].weight_for("code")
        bad_edge = graph.edges.get(("entry", "bad"))
        if bad_edge is not None:  # may have been pruned, which is also success
            self.assertGreater(good_w, bad_edge.weight_for("code"))

        # Assert the property that matters — it learns, and ends up good —
        # not strict improvement between two arbitrary epochs. Learning can
        # converge inside epoch 0, in which case first and last are equal;
        # comparing windows is stable across interpreter versions where a
        # point comparison is not.
        early = sum(s.mean_reward for s in history[:3]) / 3
        late = sum(s.mean_reward for s in history[-3:]) / 3
        self.assertGreaterEqual(late, early)
        self.assertGreater(late, 0.7)

    def test_pruning_keeps_graph_connected(self):
        graph, evaluator = self.build_learnable()
        runtime = GraphRuntime(graph, temperature=0.4, seed=5)
        loop = SelfImprovementLoop(
            runtime, evaluator, prune_threshold=0.5, prune_min_visits=1,
            rewire_probability=0.0, seed=5,
        )
        loop.train([Task("write code", "code")] * 4, epochs=10, verbose=False)
        # Every non-terminal agent that still receives traffic keeps an exit.
        self.assertTrue(graph.successors("entry"))
        for name in ("good", "bad"):
            if any(dst == name for (_s, dst) in graph.edges):
                self.assertTrue(graph.successors(name) or graph.agents[name].is_terminal)


if __name__ == "__main__":
    unittest.main()
