import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import unittest

from rsi_agents.datasets import TASKS, make_task


class TestDatasets(unittest.TestCase):
    def test_all_tasks_buildable(self):
        for name in TASKS:
            task = make_task(name, n_per_class=40, seed=0)
            self.assertGreater(len(task.positives), 0, name)
            self.assertGreater(len(task.hard_negatives), 0, name)

    def test_labels_match_oracle(self):
        # every positive must satisfy the oracle; every hard-negative must not
        for name in TASKS:
            task = make_task(name, n_per_class=60, seed=3)
            self.assertTrue(all(task.oracle(p) for p in task.positives), name)
            self.assertTrue(all(not task.oracle(n) for n in task.hard_negatives), name)

    def test_deterministic_across_calls(self):
        a = make_task("email", n_per_class=50, seed=7)
        b = make_task("email", n_per_class=50, seed=7)
        self.assertEqual(a.positives, b.positives)
        self.assertEqual(a.hard_negatives, b.hard_negatives)

    def test_unknown_task_raises(self):
        with self.assertRaises(KeyError):
            make_task("nope")


if __name__ == "__main__":
    unittest.main()
