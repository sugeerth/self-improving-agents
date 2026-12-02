import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import unittest

from rsi_agents import cli
from rsi_agents.engine import RSIEngine
from rsi_agents.datasets import make_task


class TestCLI(unittest.TestCase):
    def test_sparkline_empty(self):
        self.assertEqual(cli._sparkline([]), "")

    def test_sparkline_flat(self):
        self.assertEqual(cli._sparkline([0.5, 0.5, 0.5]), "███")

    def test_cli_runs_all(self):
        rc = cli.main(["--all", "--generations", "4"])
        self.assertEqual(rc, 0)

    def test_tiny_dataset_does_not_crash(self):
        # regression: n=1 used to raise ValueError in _sparkline / None deref
        rc = cli.main(["--task", "email", "--n", "1", "--generations", "2"])
        self.assertEqual(rc, 0)

    def test_no_meta_flag(self):
        rc = cli.main(["--task", "phone", "--generations", "4", "--no-meta"])
        self.assertEqual(rc, 0)


class TestAblationHooks(unittest.TestCase):
    def test_evaluations_reported(self):
        task = make_task("phone", n_per_class=80, seed=0)
        rep = RSIEngine(generations=6, seed=0).run(task)
        self.assertGreater(rep.evaluations, 0)

    def test_split_keeps_both_classes_in_train(self):
        # even with a tiny task, train must keep >=1 positive (proposer needs it)
        task = make_task("email", n_per_class=3, seed=0)
        rep = RSIEngine(generations=3, seed=0).run(task)
        self.assertIsNotNone(rep.champion)


if __name__ == "__main__":
    unittest.main()
