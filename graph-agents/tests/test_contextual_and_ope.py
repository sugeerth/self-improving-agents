"""Tests for v0.5: features, LinUCB, off-policy evaluation, hierarchy, stats.

Run:  python -m unittest discover -s tests -v
"""

import statistics
import unittest

from graphagents import (
    Agent,
    AgentGraph,
    DecisionLog,
    GraphRuntime,
    LinUCBModel,
    MockBackend,
    SelfImprovementLoop,
    SubgraphAgent,
    Task,
    bootstrap_mean,
    doubly_robust,
    effective_sample_size,
    hash_features,
    ips,
    paired_difference,
    snips,
    softmax_policy,
    task_features,
)
from graphagents.offpolicy import LoggedDecision


def _invert(matrix: list[list[float]]) -> list[list[float]]:
    """Gauss-Jordan inverse, used only to check the incremental updates."""
    n = len(matrix)
    a = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        a[col], a[pivot] = a[pivot], a[col]
        divisor = a[col][col]
        a[col] = [v / divisor for v in a[col]]
        for row in range(n):
            if row != col and a[row][col] != 0.0:
                factor = a[row][col]
                a[row] = [v - factor * w for v, w in zip(a[row], a[col])]
    return [row[n:] for row in a]


class TestFeatures(unittest.TestCase):
    def test_deterministic_and_normalized(self):
        a = hash_features("implement a rate limiter", dimensions=16)
        b = hash_features("implement a rate limiter", dimensions=16)
        self.assertEqual(a, b)
        norm = sum(v * v for v in a.values()) ** 0.5
        self.assertAlmostEqual(norm, 1.0, places=9)
        self.assertTrue(all(0 <= i < 16 for i in a))

    def test_shared_vocabulary_produces_overlap(self):
        a = hash_features("python code function", dimensions=64)
        b = hash_features("python function debugging", dimensions=64)
        c = hash_features("literature survey papers cited", dimensions=64)
        overlap = lambda x, y: sum(x[i] * y[i] for i in x.keys() & y.keys())
        self.assertGreater(overlap(a, b), overlap(a, c))

    def test_empty_text_is_still_usable(self):
        self.assertEqual(hash_features("", dimensions=8), {0: 1.0})

    def test_task_type_can_be_excluded(self):
        task = Task("shared words here", "code")
        with_type = task_features(task, dimensions=32, use_task_type=True)
        without = task_features(task, dimensions=32, use_task_type=False)
        self.assertNotEqual(with_type, without)


class TestLinUCB(unittest.TestCase):
    def test_sherman_morrison_matches_true_inverse(self):
        """The incremental update must equal the real matrix inverse."""
        dimensions = 6
        model = LinUCBModel(dimensions=dimensions, ridge=1.0)
        observations = [
            {0: 0.8, 3: 0.6},
            {1: 1.0},
            {2: 0.5, 4: 0.5, 5: 0.7},
            {0: 0.3, 1: 0.4, 2: 0.9},
        ]
        for x in observations:
            model.update(x, reward=0.5)

        # Rebuild A = ridge*I + sum(x x^T) and invert it directly.
        a = [[1.0 if i == j else 0.0 for j in range(dimensions)] for i in range(dimensions)]
        for x in observations:
            for i, xi in x.items():
                for j, xj in x.items():
                    a[i][j] += xi * xj
        expected = _invert(a)
        for i in range(dimensions):
            for j in range(dimensions):
                self.assertAlmostEqual(model._a_inv[i][j], expected[i][j], places=8)

    def test_learns_a_linear_reward_function(self):
        model = LinUCBModel(dimensions=4)
        # Feature 0 is good, feature 1 is bad.
        for _ in range(60):
            model.update({0: 1.0}, reward=1.0)
            model.update({1: 1.0}, reward=0.0)
        self.assertGreater(model.predict({0: 1.0}), 0.7)
        self.assertLess(model.predict({1: 1.0}), 0.3)

    def test_uncertainty_shrinks_where_evidence_accumulates(self):
        model = LinUCBModel(dimensions=4)
        seen, unseen = {0: 1.0}, {2: 1.0}
        before = model.uncertainty(seen)
        for _ in range(25):
            model.update(seen, reward=1.0)
        self.assertLess(model.uncertainty(seen), before)
        # No evidence for the unseen direction: still maximally uncertain.
        self.assertAlmostEqual(model.uncertainty(unseen), 1.0, places=6)

    def test_score_combines_prediction_and_bonus(self):
        model = LinUCBModel(dimensions=3)
        x = {0: 1.0}
        self.assertAlmostEqual(
            model.score(x, alpha=0.5), model.predict(x) + 0.5 * model.uncertainty(x), places=9
        )

    def test_decay_moves_toward_the_prior(self):
        model = LinUCBModel(dimensions=3)
        for _ in range(30):
            model.update({0: 1.0}, reward=1.0)
        confident = model.predict({0: 1.0})
        model.decay(0.1)
        self.assertLess(model.predict({0: 1.0}), confident)

    def test_roundtrip_serialization(self):
        model = LinUCBModel(dimensions=4)
        model.update({1: 1.0}, reward=0.9)
        restored = LinUCBModel.from_dict(model.to_dict())
        self.assertAlmostEqual(restored.predict({1: 1.0}), model.predict({1: 1.0}), places=9)
        self.assertEqual(restored.updates, model.updates)


class TestContextualRouting(unittest.TestCase):
    def build(self) -> AgentGraph:
        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        graph.add_agent(Agent("coder", "specialist", backend=MockBackend()))
        graph.add_agent(Agent("writer", "specialist", backend=MockBackend()))
        graph.add_agent(Agent("sink", "synth", is_terminal=True))
        for worker in ("coder", "writer"):
            graph.add_edge("entry", worker)
            graph.add_edge(worker, "sink")
        return graph

    @staticmethod
    def evaluator(trace) -> float:
        wants_code = "python" in trace.task.prompt.lower()
        if "coder" in trace.path:
            return 0.9 if wants_code else 0.1
        if "writer" in trace.path:
            return 0.1 if wants_code else 0.9
        return 0.0

    def test_routes_unseen_tasks_by_their_words(self):
        """The point of contextual routing: no label needed."""
        graph = self.build()
        runtime = GraphRuntime(
            graph, strategy="contextual", context_alpha=0.3,
            context_use_task_type=False, max_hops=3, seed=1,
        )
        loop = SelfImprovementLoop(
            runtime, self.evaluator, mode="ema", rewire_probability=0.0,
            prune_min_visits=999, seed=1,
        )
        training = [
            Task("write python code for sorting", "a"),
            Task("debug this python code", "a"),
            Task("draft an essay about poetry", "b"),
            Task("write an essay on poetry themes", "b"),
        ]
        loop.train(training, epochs=25, verbose=False)

        runtime.context_alpha = 0.0   # exploit only
        # Unseen prompts, unseen task_type.
        code_task = runtime.run(Task("python code that parses input", "never_seen"))
        prose_task = runtime.run(Task("an essay exploring poetry", "never_seen"))
        self.assertIn("coder", code_task.path)
        self.assertIn("writer", prose_task.path)

    def test_models_are_created_and_trained_per_edge(self):
        graph = self.build()
        runtime = GraphRuntime(graph, strategy="contextual", max_hops=3, seed=0)
        loop = SelfImprovementLoop(
            runtime, self.evaluator, rewire_probability=0.0, prune_min_visits=999, seed=0
        )
        loop.train([Task("write python code", "a")] * 4, epochs=3, verbose=False)
        model = graph.edges[("entry", "coder")].model
        self.assertIsNotNone(model)
        self.assertGreater(model.updates, 0)

    def test_unknown_strategy_still_rejected(self):
        with self.assertRaises(ValueError):
            GraphRuntime(self.build(), strategy="contextualish")


class TestOffPolicyEvaluation(unittest.TestCase):
    def synthetic_log(self, n: int = 4000) -> DecisionLog:
        """Logging policy picks A 80% / B 20%; A pays 1.0, B pays 0.0."""
        log = DecisionLog()
        a, b = ("s", "A"), ("s", "B")
        for i in range(n):
            chose_a = (i % 10) < 8
            log.decisions.append(LoggedDecision(
                context="ctx",
                options=[a, b],
                chosen=a if chose_a else b,
                propensity=0.8 if chose_a else 0.2,
                reward=1.0 if chose_a else 0.0,
            ))
        return log

    def test_ips_recovers_a_known_policy_value(self):
        log = self.synthetic_log()
        a, b = ("s", "A"), ("s", "B")
        # Target always picks A -> true value 1.0.
        always_a = lambda ctx, options: {a: 1.0, b: 0.0}
        self.assertAlmostEqual(ips(log, always_a), 1.0, places=6)
        self.assertAlmostEqual(snips(log, always_a), 1.0, places=6)
        # Target always picks B -> true value 0.0.
        always_b = lambda ctx, options: {a: 0.0, b: 1.0}
        self.assertAlmostEqual(ips(log, always_b), 0.0, places=6)

    def test_ips_recovers_a_mixed_policy(self):
        log = self.synthetic_log()
        a, b = ("s", "A"), ("s", "B")
        half = lambda ctx, options: {a: 0.5, b: 0.5}
        self.assertAlmostEqual(ips(log, half), 0.5, places=6)

    def test_snips_cannot_exceed_observed_reward_range(self):
        log = self.synthetic_log()
        a, b = ("s", "A"), ("s", "B")
        skewed = lambda ctx, options: {a: 0.99, b: 0.01}
        value = snips(log, skewed)
        self.assertGreaterEqual(value, 0.0)
        self.assertLessEqual(value, 1.0)

    def test_doubly_robust_agrees_on_clean_data(self):
        log = self.synthetic_log()
        a, b = ("s", "A"), ("s", "B")
        always_a = lambda ctx, options: {a: 1.0, b: 0.0}
        self.assertAlmostEqual(doubly_robust(log, always_a), 1.0, places=6)

    def test_effective_sample_size_penalizes_mismatch(self):
        log = self.synthetic_log()
        a, b = ("s", "A"), ("s", "B")
        matched = lambda ctx, options: {a: 0.8, b: 0.2}     # equals logging
        mismatched = lambda ctx, options: {a: 0.0, b: 1.0}  # only rare actions
        self.assertGreater(
            effective_sample_size(log, matched),
            effective_sample_size(log, mismatched),
        )

    def test_recording_from_traces_uses_softmax_propensities(self):
        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        graph.add_agent(Agent("x", "worker"))
        graph.add_agent(Agent("y", "worker"))
        graph.add_agent(Agent("sink", "synth", is_terminal=True))
        for w in ("x", "y"):
            graph.add_edge("entry", w)
            graph.add_edge(w, "sink")

        runtime = GraphRuntime(graph, strategy="softmax", temperature=0.5, seed=0)
        log = DecisionLog()
        for _ in range(20):
            trace = runtime.run(Task("t", "code"))
            trace.reward = 0.7
            log.record_trace(trace)
        self.assertEqual(len(log), 20)          # first decision per run
        self.assertTrue(all(0 < d.propensity <= 1 for d in log.decisions))

        # A policy identical to the logging policy should estimate the
        # logged mean reward.
        target = softmax_policy(graph, temperature=0.5)
        self.assertAlmostEqual(snips(log, target), 0.7, places=6)

    def test_empty_log_is_safe(self):
        empty = DecisionLog()
        target = lambda ctx, options: {}
        self.assertEqual(ips(empty, target), 0.0)
        self.assertEqual(snips(empty, target), 0.0)
        self.assertEqual(doubly_robust(empty, target), 0.0)


class TestHierarchy(unittest.TestCase):
    def team(self, skill: float) -> AgentGraph:
        graph = AgentGraph()
        graph.add_agent(Agent("lead", "team lead", is_entry=True))
        graph.add_agent(Agent(
            "member", "specialist", backend=MockBackend(default_skill=skill)
        ))
        graph.add_agent(Agent("done", "team output", is_terminal=True))
        graph.add_edge("lead", "member")
        graph.add_edge("member", "done")
        return graph

    def test_subgraph_behaves_as_an_agent(self):
        agent = SubgraphAgent("alpha_team", "team", self.team(0.9))
        message = agent.handle(Task("do the thing", "code"), [])
        self.assertEqual(message.sender, "alpha_team")
        self.assertIn("alpha_team via", message.content)
        self.assertEqual(agent.last_trace.path[-1], "done")

    def test_parent_graph_learns_which_team_to_use(self):
        parent = AgentGraph()
        parent.add_agent(Agent("router", "dispatcher", is_entry=True))
        parent.add_agent(SubgraphAgent("strong_team", "team", self.team(0.95)))
        parent.add_agent(SubgraphAgent("weak_team", "team", self.team(0.05)))
        parent.add_agent(Agent("out", "publisher", is_terminal=True))
        for team in ("strong_team", "weak_team"):
            parent.add_edge("router", team)
            parent.add_edge(team, "out")

        def evaluator(trace):
            if "strong_team" in trace.path:
                return 0.95
            return 0.05 if "weak_team" in trace.path else 0.0

        runtime = GraphRuntime(parent, strategy="ucb", max_hops=3, seed=0)
        loop = SelfImprovementLoop(
            runtime, evaluator, mode="ema", learning_rate=0.4,
            rewire_probability=0.0, prune_min_visits=999, seed=0,
        )
        history = loop.train([Task("t", "code")] * 6, epochs=10, verbose=False)
        self.assertGreater(
            parent.edges[("router", "strong_team")].weight_for("code"),
            parent.edges[("router", "weak_team")].weight_for("code"),
        )
        self.assertGreater(history[-1].mean_reward, 0.7)

    def test_nested_cost_is_reported_from_the_inner_run(self):
        graph = AgentGraph()
        graph.add_agent(Agent("lead", "lead", is_entry=True))
        graph.add_agent(Agent(
            "member", "worker", backend=MockBackend(cost_per_call=3.0)
        ))
        graph.add_agent(Agent("done", "out", is_terminal=True))
        graph.add_edge("lead", "member")
        graph.add_edge("member", "done")

        agent = SubgraphAgent("team", "team", graph)
        agent.handle(Task("t"), [])
        self.assertAlmostEqual(agent.cost_per_call, 3.0)


class TestStatistics(unittest.TestCase):
    def test_bootstrap_interval_brackets_the_mean(self):
        samples = [0.5, 0.55, 0.6, 0.45, 0.52, 0.58]
        interval = bootstrap_mean(samples, resamples=500, seed=0)
        self.assertLessEqual(interval.low, interval.point)
        self.assertLessEqual(interval.point, interval.high)
        self.assertAlmostEqual(interval.point, statistics.mean(samples), places=9)

    def test_identical_samples_give_a_degenerate_interval(self):
        interval = bootstrap_mean([0.4] * 12, resamples=200, seed=0)
        self.assertAlmostEqual(interval.low, 0.4, places=9)
        self.assertAlmostEqual(interval.high, 0.4, places=9)

    def test_paired_difference_detects_a_consistent_shift(self):
        a = [0.80, 0.82, 0.79, 0.81, 0.83, 0.78]
        b = [x - 0.10 for x in a]           # b is uniformly worse
        diff = paired_difference(a, b, resamples=800, seed=0)
        self.assertTrue(diff.excludes_zero)
        self.assertAlmostEqual(diff.point, 0.10, places=6)

    def test_paired_difference_reports_nothing_when_there_is_nothing(self):
        a = [0.5, 0.7, 0.3, 0.6, 0.4, 0.55]
        b = [0.52, 0.68, 0.31, 0.62, 0.38, 0.54]
        self.assertFalse(paired_difference(a, b, resamples=800, seed=0).excludes_zero)

    def test_mismatched_lengths_rejected(self):
        with self.assertRaises(ValueError):
            paired_difference([0.1, 0.2], [0.1])


if __name__ == "__main__":
    unittest.main()
