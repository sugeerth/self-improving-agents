"""Tests for the load-bearing graph intelligence.

Each test asserts the *property the algorithm exists to guarantee*, and
where a cheaper heuristic would get it wrong, the test says so explicitly.

Run:  python -m unittest discover -s tests -v
"""

import unittest

from graphagents import (
    Agent,
    AgentEvolver,
    AgentGraph,
    GraphRuntime,
    MockBackend,
    SelfImprovementLoop,
    Task,
)
from graphagents.algorithms import algebraic_connectivity, reachable_from


def gated_graph() -> AgentGraph:
    """entry -> gate -> {sink (terminal), dead_end}.

    `gate` has two successors, so a degree-based prune rule considers the
    gate->sink edge expendable. It is not: removing it strands every run.
    """
    graph = AgentGraph()
    graph.add_agent(Agent("entry", "router", is_entry=True))
    graph.add_agent(Agent("gate", "worker"))
    graph.add_agent(Agent("dead_end", "worker"))
    graph.add_agent(Agent("sink", "synth", is_terminal=True))
    graph.add_edge("entry", "gate")
    graph.add_edge("gate", "sink", weight=0.05)
    graph.add_edge("gate", "dead_end", weight=0.5)
    return graph


class TestReachability(unittest.TestCase):
    def test_reachable_from_respects_skip(self):
        edges = {("a", "b"): 1.0, ("b", "c"): 1.0, ("a", "d"): 1.0}
        self.assertEqual(reachable_from(["a"], edges), {"a", "b", "c", "d"})
        self.assertEqual(reachable_from(["a"], edges, skip=("a", "b")), {"a", "d"})

    def test_severs_completion_detects_the_cut_edge(self):
        graph = gated_graph()
        self.assertTrue(graph.severs_completion(("gate", "sink")))
        self.assertFalse(graph.severs_completion(("gate", "dead_end")))

    def test_prune_refuses_to_strand_runs(self):
        """The regression the degree heuristic cannot catch."""
        graph = gated_graph()
        for stats in graph.edges.values():
            stats.visits = 50
        # Degree rule alone would allow it: gate has 2 successors.
        self.assertGreater(len(graph.successors("gate")), 1)

        runtime = GraphRuntime(graph, seed=0)
        loop = SelfImprovementLoop(
            runtime, lambda t: 0.5, prune_threshold=0.3, prune_min_visits=1,
            rewire_probability=0.0, seed=0,
        )
        pruned = loop._prune()
        self.assertNotIn(("gate", "sink"), pruned)
        self.assertIn(("gate", "sink"), graph.edges)
        # And a run can still complete.
        self.assertEqual(runtime.run(Task("go")).path[-1], "sink")

    def test_prune_still_removes_genuinely_expendable_edges(self):
        """Safety must not become paralysis."""
        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        graph.add_agent(Agent("good", "worker"))
        graph.add_agent(Agent("bad", "worker"))
        graph.add_agent(Agent("sink", "synth", is_terminal=True))
        graph.add_edge("entry", "good", weight=0.9)
        graph.add_edge("entry", "bad", weight=0.05)
        graph.add_edge("good", "sink")
        graph.add_edge("bad", "sink")
        for stats in graph.edges.values():
            stats.visits = 50

        loop = SelfImprovementLoop(
            GraphRuntime(graph, seed=0), lambda t: 0.5,
            prune_threshold=0.3, prune_min_visits=1, rewire_probability=0.0, seed=0,
        )
        self.assertIn(("entry", "bad"), loop._prune())


class TestAlgebraicConnectivity(unittest.TestCase):
    def test_disconnected_graph_scores_zero(self):
        nodes = ["a", "b", "c", "d"]
        edges = {("a", "b"): 1.0, ("c", "d"): 1.0}   # two components
        self.assertAlmostEqual(algebraic_connectivity(nodes, edges), 0.0, places=6)

    def test_denser_graph_is_more_connected(self):
        nodes = ["a", "b", "c", "d"]
        path = {("a", "b"): 1.0, ("b", "c"): 1.0, ("c", "d"): 1.0}
        clique = dict(path)
        clique.update({("a", "c"): 1.0, ("a", "d"): 1.0, ("b", "d"): 1.0})
        self.assertGreater(
            algebraic_connectivity(nodes, clique),
            algebraic_connectivity(nodes, path),
        )

    def test_known_value_for_a_complete_graph(self):
        """K_n has algebraic connectivity exactly n (undirected projection
        doubles each unit edge here, so K_3 -> 2 * 3 = 6... check n=3)."""
        nodes = ["a", "b", "c"]
        # Single direction each, weight 1 -> undirected weight 1 per pair.
        edges = {("a", "b"): 1.0, ("b", "c"): 1.0, ("a", "c"): 1.0}
        # For K_3 with unit weights, lambda_2 = 3.
        self.assertAlmostEqual(algebraic_connectivity(nodes, edges), 3.0, places=4)

    def test_graph_exposes_health_readout(self):
        graph = gated_graph()
        self.assertGreater(graph.algebraic_connectivity(), 0.0)
        graph.remove_edge("entry", "gate")
        graph.remove_edge("gate", "sink")
        graph.remove_edge("gate", "dead_end")
        self.assertAlmostEqual(graph.algebraic_connectivity(), 0.0, places=6)


class TestFlowRestrictedBetweenness(unittest.TestCase):
    """The measure must count only routes tasks can actually take.

    Regression guard for a real bug: with all-pairs betweenness the demo
    graph crowned its *weakest* agents as bottlenecks and cloned them,
    because peripheral agents sit between other peripheral agents on paths
    no task ever runs.
    """

    def peripheral_world(self) -> AgentGraph:
        # Task flow: entry -> worker -> sink. Separately, two peripheral
        # agents route through `bystander`, which no task ever reaches.
        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        graph.add_agent(Agent("worker", "worker"))
        graph.add_agent(Agent("sink", "synth", is_terminal=True))
        graph.add_agent(Agent("p1", "peripheral"))
        graph.add_agent(Agent("bystander", "peripheral"))
        graph.add_agent(Agent("p2", "peripheral"))
        graph.add_edge("entry", "worker")
        graph.add_edge("worker", "sink")
        graph.add_edge("p1", "bystander")
        graph.add_edge("bystander", "p2")
        return graph

    def test_flow_betweenness_ignores_paths_no_task_takes(self):
        graph = self.peripheral_world()
        flow = graph.bottlenecks()                  # entry -> terminal only
        all_pairs = graph.bottlenecks(flow_only=False)

        # All-pairs credits the bystander for a route tasks never run.
        self.assertGreater(all_pairs["bystander"], 0.0)
        # Flow-restricted correctly gives it nothing, and credits the
        # agent that actually sits on the task route.
        self.assertEqual(flow["bystander"], 0.0)
        self.assertGreater(flow["worker"], 0.0)

    def test_evolver_does_not_clone_an_off_route_agent(self):
        graph = self.peripheral_world()
        events = AgentEvolver(mutation_rate=0.0, clone_dominance=1.2, seed=0).evolve(graph)
        self.assertNotIn("bystander_clone", graph.agents, events)

    def test_evolver_skips_underperforming_bottlenecks(self):
        """Widening the road to nowhere is not an improvement."""
        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        graph.add_agent(Agent("weak_hub", "chokepoint"))
        graph.add_agent(Agent("strong", "worker"))
        graph.add_agent(Agent("sink", "synth", is_terminal=True))
        graph.add_edge("entry", "weak_hub")
        graph.add_edge("entry", "strong")
        graph.add_edge("weak_hub", "sink")
        graph.add_edge("strong", "sink")

        evolver = AgentEvolver(mutation_rate=0.0, clone_dominance=0.5, seed=0)
        evolver.reward_ema = {"weak_hub": 0.05, "strong": 0.95}
        evolver.evolve(graph)
        self.assertNotIn("weak_hub_clone", graph.agents)


class TestCommunityDiverseFanout(unittest.TestCase):
    def clustered_world(self) -> AgentGraph:
        """Two tight clusters of interchangeable agents."""
        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        graph.add_agent(Agent("sink", "synth", is_terminal=True))
        for name in ("a1", "a2", "a3", "b1", "b2", "b3"):
            graph.add_agent(Agent(name, "worker", backend=MockBackend()))
            graph.add_edge("entry", name)
            graph.add_edge(name, "sink")
        for group in (("a1", "a2", "a3"), ("b1", "b2", "b3")):
            for x in group:
                for y in group:
                    if x != y:
                        graph.add_edge(x, y, weight=0.9)
        return graph

    def test_communities_recover_the_two_clusters(self):
        communities = self.clustered_world().communities()
        self.assertEqual(communities["a1"], communities["a2"])
        self.assertEqual(communities["a2"], communities["a3"])
        self.assertEqual(communities["b1"], communities["b2"])
        self.assertNotEqual(communities["a1"], communities["b1"])

    def test_diverse_fanout_spans_both_clusters(self):
        """Coverage: with diversity on, the frontier is never two clones."""
        def coverage(diverse: bool) -> float:
            hits = 0
            for seed in range(30):
                graph = self.clustered_world()
                runtime = GraphRuntime(
                    graph, fanout=2, diverse_fanout=diverse, max_hops=3, seed=seed
                )
                viewpoints = {
                    name[0] for name in runtime.run(Task("go")).path
                    if name[0] in ("a", "b")
                }
                hits += len(viewpoints) == 2
            return hits / 30

        self.assertEqual(coverage(True), 1.0)          # always both viewpoints
        self.assertLess(coverage(False), 1.0)          # sometimes redundant

    def test_diversity_is_a_noop_without_fanout(self):
        graph = self.clustered_world()
        runtime = GraphRuntime(graph, fanout=1, diverse_fanout=True, seed=0)
        self.assertEqual(runtime.run(Task("go")).path[-1], "sink")


class TestThompsonAndReinforce(unittest.TestCase):
    def bandit_graph(self) -> AgentGraph:
        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        graph.add_agent(Agent("good", "worker", backend=MockBackend({"code": 0.9})))
        graph.add_agent(Agent("bad", "worker", backend=MockBackend({"code": 0.1})))
        graph.add_agent(Agent("sink", "synth", is_terminal=True))
        graph.add_edge("entry", "good")
        graph.add_edge("entry", "bad")
        graph.add_edge("good", "sink")
        graph.add_edge("bad", "sink")
        return graph

    @staticmethod
    def skill_evaluator(graph):
        def evaluate(trace):
            skills = [
                graph.agents[n].backend.skill_for("code")
                for n in trace.path if n in ("good", "bad")
            ]
            return sum(skills) / len(skills) if skills else 0.0
        return evaluate

    def test_posteriors_accumulate_evidence(self):
        graph = self.bandit_graph()
        runtime = GraphRuntime(graph, strategy="thompson", seed=0)
        loop = SelfImprovementLoop(
            runtime, self.skill_evaluator(graph), rewire_probability=0.0,
            prune_min_visits=999, seed=0,
        )
        loop.train([Task("t", "code")] * 8, epochs=6, verbose=False)
        good_alpha, good_beta = graph.edges[("entry", "good")].posterior_for("code")
        bad_alpha, bad_beta = graph.edges[("entry", "bad")].posterior_for("code")
        # Posterior means should separate the arms.
        self.assertGreater(
            good_alpha / (good_alpha + good_beta),
            bad_alpha / (bad_alpha + bad_beta),
        )

    def test_thompson_learns_the_better_arm(self):
        graph = self.bandit_graph()
        runtime = GraphRuntime(graph, strategy="thompson", seed=2)
        loop = SelfImprovementLoop(
            runtime, self.skill_evaluator(graph), rewire_probability=0.0,
            prune_min_visits=999, seed=2,
        )
        history = loop.train([Task("t", "code")] * 10, epochs=12, verbose=False)
        self.assertGreater(history[-1].mean_reward, 0.75)

    def test_reinforce_requires_a_stochastic_policy(self):
        runtime = GraphRuntime(self.bandit_graph(), strategy="ucb", seed=0)
        with self.assertRaises(ValueError):
            SelfImprovementLoop(runtime, lambda t: 0.5, mode="reinforce")

    def test_reinforce_pushes_down_unchosen_alternatives(self):
        """The distinguishing property of a true policy gradient."""
        graph = self.bandit_graph()
        runtime = GraphRuntime(graph, strategy="softmax", temperature=0.5, seed=1)
        loop = SelfImprovementLoop(
            runtime, self.skill_evaluator(graph), mode="reinforce",
            learning_rate=0.5, rewire_probability=0.0, prune_min_visits=999, seed=1,
        )
        loop.train([Task("t", "code")] * 10, epochs=15, verbose=False)
        self.assertGreater(
            graph.edges[("entry", "good")].weight_for("code"),
            graph.edges[("entry", "bad")].weight_for("code"),
        )

    def test_decisions_record_probabilities_only_for_softmax(self):
        graph = self.bandit_graph()
        softmax_trace = GraphRuntime(graph, strategy="softmax", seed=0).run(Task("t", "code"))
        ucb_trace = GraphRuntime(graph, strategy="ucb", seed=0).run(Task("t", "code"))
        self.assertTrue(all(d.probs is not None for d in softmax_trace.decisions))
        self.assertTrue(all(d.probs is None for d in ucb_trace.decisions))
        # Probabilities are a distribution over the offered options.
        for decision in softmax_trace.decisions:
            self.assertAlmostEqual(sum(decision.probs), 1.0, places=6)
            self.assertEqual(len(decision.probs), len(decision.options))


class TestCreditAssignment(unittest.TestCase):
    def test_credit_decay_favors_later_decisions(self):
        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        graph.add_agent(Agent("mid", "worker"))
        graph.add_agent(Agent("sink", "synth", is_terminal=True))
        graph.add_edge("entry", "mid", weight=0.5)
        graph.add_edge("mid", "sink", weight=0.5)

        runtime = GraphRuntime(graph, seed=0)
        loop = SelfImprovementLoop(
            runtime, lambda t: 1.0, mode="ema", learning_rate=0.5,
            credit_decay=0.5, rewire_probability=0.0, prune_min_visits=999, seed=0,
        )
        loop.run_epoch([Task("t")], epoch=0)
        early = graph.edges[("entry", "mid")].weight
        late = graph.edges[("mid", "sink")].weight
        # The decision nearest the reward gets the larger update.
        self.assertGreater(late, early)

    def test_adaptive_lr_damps_repeatedly_updated_edges(self):
        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        graph.add_agent(Agent("sink", "synth", is_terminal=True))
        graph.add_edge("entry", "sink", weight=0.5)

        runtime = GraphRuntime(graph, seed=0)
        loop = SelfImprovementLoop(
            runtime, lambda t: 1.0, mode="ema", learning_rate=0.5,
            adaptive_lr=True, rewire_probability=0.0, prune_min_visits=999, seed=0,
        )
        loop.run_epoch([Task("t")], epoch=0)
        first_jump = graph.edges[("entry", "sink")].weight - 0.5
        before = graph.edges[("entry", "sink")].weight
        for epoch in range(1, 6):
            loop.run_epoch([Task("t")], epoch=epoch)
        self.assertGreater(graph.edges[("entry", "sink")].grad_sq, 0.0)
        # Steps shrink as evidence accumulates.
        self.assertLess(graph.edges[("entry", "sink")].weight - before, first_jump * 5)

    def test_invalid_settings_rejected(self):
        runtime = GraphRuntime(AgentGraph(), seed=0)
        with self.assertRaises(ValueError):
            SelfImprovementLoop(runtime, lambda t: 0.5, credit_decay=0.0)
        with self.assertRaises(ValueError):
            SelfImprovementLoop(runtime, lambda t: 0.5, rewire_strategy="telepathy")


class TestOptimisticRewiring(unittest.TestCase):
    def test_rewires_toward_the_best_performing_agent(self):
        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        graph.add_agent(Agent("star", "worker"))
        graph.add_agent(Agent("dud", "worker"))
        graph.add_agent(Agent("sink", "synth", is_terminal=True))
        graph.add_edge("entry", "star")
        graph.add_edge("star", "sink")
        graph.add_edge("dud", "sink")

        loop = SelfImprovementLoop(
            GraphRuntime(graph, seed=0), lambda t: 0.5,
            rewire_probability=1.0, rewire_strategy="optimistic", seed=0,
        )
        loop.node_reward = {"star": 0.95, "dud": 0.05}
        added = loop._rewire()
        self.assertTrue(added)
        self.assertEqual(added[0][1], "star")   # wired toward the strong agent


class TestPolicyEntropy(unittest.TestCase):
    def test_entropy_falls_as_routing_becomes_decisive(self):
        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        graph.add_agent(Agent("good", "worker", backend=MockBackend({"code": 0.95})))
        graph.add_agent(Agent("bad", "worker", backend=MockBackend({"code": 0.05})))
        graph.add_agent(Agent("sink", "synth", is_terminal=True))
        graph.add_edge("entry", "good")
        graph.add_edge("entry", "bad")
        graph.add_edge("good", "sink")
        graph.add_edge("bad", "sink")

        def evaluator(trace):
            skills = [
                graph.agents[n].backend.skill_for("code")
                for n in trace.path if n in ("good", "bad")
            ]
            return sum(skills) / len(skills) if skills else 0.0

        # A slow learning rate so convergence spans epochs rather than
        # finishing inside epoch 0.
        runtime = GraphRuntime(graph, strategy="softmax", temperature=0.4, seed=0)
        loop = SelfImprovementLoop(
            runtime, evaluator, mode="advantage", learning_rate=0.03,
            rewire_probability=0.0, prune_min_visits=999, seed=0,
        )
        history = loop.train([Task("t", "code")] * 12, epochs=14, verbose=False)

        # Per-epoch entropy is quantized (2 options x 12 samples), so
        # compare windows rather than two noisy point estimates.
        early = sum(s.policy_entropy for s in history[:3]) / 3
        late = sum(s.policy_entropy for s in history[-3:]) / 3
        self.assertGreater(early, late + 0.2)
        self.assertLessEqual(max(s.policy_entropy for s in history), 1.0)


if __name__ == "__main__":
    unittest.main()
