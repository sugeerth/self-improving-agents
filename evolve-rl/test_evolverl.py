"""Run with: python -m unittest -v"""
import random
import unittest

import torch

import tasks
import train_cpu
from curriculum import ARMS, BanditCurriculum, UniformCurriculum
from tasks import Task, reward

EXAMPLE = Task(7, (("add", 8), ("mul", 3), ("sub", 4)))


class TaskTests(unittest.TestCase):
    def test_trace_of_worked_example(self):
        self.assertEqual(EXAMPLE.trace(), (5, 5, 1))

    def test_prompt_names_every_step(self):
        self.assertEqual(EXAMPLE.prompt(),
                         "Start at 7. Then add 8, multiply by 3, subtract 4. Reduce modulo 10 after each operation.")

    def test_splits_are_disjoint(self):
        rng = random.Random(0)
        seen = {split: {tasks.sample("mixed", 3, split, rng) for _ in range(300)} for split in tasks.SPLITS}
        self.assertFalse(seen["train"] & seen["reference"])
        self.assertFalse(seen["train"] & seen["test"])
        self.assertFalse(seen["reference"] & seen["test"])

    def test_split_depends_only_on_content(self):
        self.assertEqual(EXAMPLE.split(), Task(7, (("add", 8), ("mul", 3), ("sub", 4))).split())


class RewardTests(unittest.TestCase):
    def test_exact_answer_scores_one_under_every_reward(self):
        for kind in tasks.REWARDS:
            self.assertEqual(reward(EXAMPLE, (5, 5, 1), kind), 1.0)

    def test_positional_gives_partial_credit(self):
        self.assertAlmostEqual(reward(EXAMPLE, (5, 5, 0), "positional"), 0.2)
        self.assertEqual(reward(EXAMPLE, (4, 2, 8), "positional"), 0.0)

    def test_sparse_gives_no_partial_credit(self):
        self.assertEqual(reward(EXAMPLE, (5, 5, 0), "sparse"), 0.0)

    def test_local_credits_correct_steps_after_an_error(self):
        # 4 is wrong, but 4*3=2 and 2-4=8 are correct operations on what came before.
        self.assertAlmostEqual(reward(EXAMPLE, (4, 2, 8), "local"), 0.2)

    def test_wrong_length_scores_zero(self):
        self.assertEqual(reward(EXAMPLE, (5, 5), "positional"), 0.0)

    def test_tensor_rewards_match_reference(self):
        rng = random.Random(1)
        batch_tasks = [tasks.generate("mixed", 4, rng) for _ in range(40)]
        batch = train_cpu.encode(batch_tasks)
        predictions = torch.randint(0, tasks.MOD, batch["trace"].shape, generator=torch.Generator().manual_seed(0))
        predictions[:5] = batch["trace"][:5]
        for kind in tasks.REWARDS:
            expected = [reward(t, tuple(p.tolist()), kind) for t, p in zip(batch_tasks, predictions)]
            actual = train_cpu.rewards(predictions, batch, kind).tolist()
            for a, e in zip(actual, expected):
                self.assertAlmostEqual(a, e, places=6)


class CurriculumTests(unittest.TestCase):
    def test_bandit_concentrates_on_the_useful_arm(self):
        bandit = BanditCurriculum(random.Random(0))
        useful = ARMS[3]
        for _ in range(400):
            arm = bandit.select()
            bandit.update(arm, 1.0 if arm == useful else 0.0)
        self.assertEqual(max(bandit.count, key=bandit.count.get), useful)

    def test_bandit_tries_every_arm(self):
        bandit = BanditCurriculum(random.Random(0))
        for _ in range(len(ARMS) * 2):
            bandit.update(bandit.select(), 0.0)
        self.assertTrue(all(n > 0 for n in bandit.count.values()))

    def test_uniform_ignores_feedback(self):
        uniform = UniformCurriculum(random.Random(0))
        uniform.update(ARMS[0], 100.0)
        self.assertIn(uniform.select(), ARMS)


class TrainingTests(unittest.TestCase):
    def test_every_mode_runs_and_reports_metrics(self):
        for mode in train_cpu.MODES:
            run = train_cpu.train(mode, seed=0, steps=5, eval_every=5)
            self.assertEqual(sum(run["picks"].values()), 5)
            self.assertEqual(run["rollouts"], 5 * 16 * 8)
            self.assertIn("full_trace", run["final"]["in_dist"])

    def test_same_seed_gives_same_result(self):
        first = train_cpu.train("progress", seed=3, steps=10, eval_every=10)
        second = train_cpu.train("progress", seed=3, steps=10, eval_every=10)
        self.assertEqual(first["final"], second["final"])
        self.assertEqual(first["picks"], second["picks"])

    def test_training_beats_the_untrained_policy(self):
        run = train_cpu.train("uniform", seed=0, steps=400, reward_kind="sparse", eval_every=400)
        self.assertGreater(run["final"]["in_dist"]["full_trace"], run["before"]["in_dist"]["full_trace"] + 0.05)


if __name__ == "__main__":
    unittest.main()
