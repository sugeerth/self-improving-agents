import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import unittest

from rsi_agents.datasets import make_task
from rsi_agents.engine import RSIEngine


class TestEngine(unittest.TestCase):
    def _run(self, task_name, seed=0, generations=16):
        task = make_task(task_name, n_per_class=120, seed=0)
        eng = RSIEngine(generations=generations, seed=seed, use_llm=False)
        return eng.run(task)

    def test_produces_champion_and_curve(self):
        rep = self._run("email")
        self.assertIsNotNone(rep.champion)
        self.assertEqual(len(rep.val_f1_curve), 17)  # gen 0..16

    def test_self_improves_on_learnable_task(self):
        # email/phone start weak and must measurably improve held-out F1
        for name in ("email", "phone"):
            rep = self._run(name)
            self.assertGreater(rep.improvement, 0.1, f"{name} did not improve")

    def test_curve_is_monotonic_in_train_fitness(self):
        # the archived champion's TRAIN f1 must never regress (elitism)
        rep = self._run("phone")
        for a, b in zip(rep.train_f1_curve, rep.train_f1_curve[1:]):
            self.assertGreaterEqual(b + 1e-9, a)

    def test_deterministic(self):
        a = self._run("hexcolor", seed=1)
        b = self._run("hexcolor", seed=1)
        self.assertEqual(a.champion.pattern, b.champion.pattern)
        self.assertEqual(a.val_f1_curve, b.val_f1_curve)

    def test_champion_is_safe_and_compiles(self):
        import re
        rep = self._run("ipv4")
        re.compile(rep.champion.pattern)  # must not raise


if __name__ == "__main__":
    unittest.main()
