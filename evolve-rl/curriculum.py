"""Curricula: policies that decide which kind of task to train on next.

An arm is one (skill, chain length) pair. Every curriculum exposes the same two
methods, so the training loop does not care which one it is driving:

    select()            -> the arm to train on next
    update(arm, signal) -> feedback on how useful that arm turned out to be
"""
from __future__ import annotations

import math
import random

from tasks import SKILLS, TRAIN_LENGTHS

Arm = tuple[str, int]
ARMS: tuple[Arm, ...] = tuple((skill, length) for skill in SKILLS for length in TRAIN_LENGTHS)


class UniformCurriculum:
    """Baseline: every arm is equally likely, feedback is ignored."""

    def __init__(self, rng: random.Random, arms: tuple[Arm, ...] = ARMS):
        self.arms, self.rng = arms, rng

    def select(self) -> Arm:
        return self.rng.choice(self.arms)

    def update(self, arm: Arm, signal: float) -> None:
        pass


class BanditCurriculum:
    """Upper-confidence-bound bandit over arms.

        a* = argmax_a  Q(a) + c * sqrt(log(N + 1) / (n_a + 1))
        Q(a) <- Q(a) + alpha * (signal - Q(a))

    Q tracks a recency-weighted average of the signal, because how useful an arm
    is changes as the solver improves.
    """

    def __init__(self, rng: random.Random, arms: tuple[Arm, ...] = ARMS,
                 exploration: float = 0.5, step_size: float = 0.3):
        self.arms, self.rng = arms, rng
        self.exploration, self.step_size = exploration, step_size
        self.value = {arm: 0.0 for arm in arms}
        self.count = {arm: 0 for arm in arms}

    def select(self) -> Arm:
        total = sum(self.count.values())

        def score(arm: Arm) -> float:
            bonus = self.exploration * math.sqrt(math.log(total + 1) / (self.count[arm] + 1))
            return self.value[arm] + bonus

        best = max(score(arm) for arm in self.arms)
        return self.rng.choice([arm for arm in self.arms if score(arm) == best])

    def update(self, arm: Arm, signal: float) -> None:
        self.count[arm] += 1
        self.value[arm] += self.step_size * (signal - self.value[arm])
