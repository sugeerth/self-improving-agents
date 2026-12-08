"""Reasoning tasks with a deterministic verifier.

A task is a chain of modular-arithmetic steps: start at a digit, apply
(operation, operand) pairs, reduce modulo 10 after each one. The answer is the
full trace of intermediate values, so every step can be checked on its own.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

MOD = 10
OPS = ("add", "sub", "mul")
SKILLS = {"add": ("add",), "sub": ("sub",), "mul": ("mul",), "mixed": OPS}
TRAIN_LENGTHS = (1, 2, 3, 4)
OOD_LENGTHS = (6, 8)
SPLITS = ("train", "reference", "test")


def apply(op: str, value: int, operand: int) -> int:
    if op == "add":
        return (value + operand) % MOD
    if op == "sub":
        return (value - operand) % MOD
    if op == "mul":
        return (value * operand) % MOD
    raise ValueError(f"unknown operation: {op}")


@dataclass(frozen=True)
class Task:
    start: int
    steps: tuple[tuple[str, int], ...]

    def trace(self) -> tuple[int, ...]:
        """The verified answer: the value after each step."""
        values, value = [], self.start
        for op, operand in self.steps:
            value = apply(op, value, operand)
            values.append(value)
        return tuple(values)

    def split(self) -> str:
        """Which split this task belongs to, decided by its content alone.

        Hashing the task makes the three splits disjoint by construction: the
        same task can never be drawn for both training and evaluation.
        """
        bucket = hashlib.sha256(repr((self.start, self.steps)).encode()).digest()[0] % 10
        return "reference" if bucket == 0 else "test" if bucket == 1 else "train"

    def prompt(self) -> str:
        words = {"add": "add", "sub": "subtract", "mul": "multiply by"}
        steps = ", ".join(f"{words[op]} {operand}" for op, operand in self.steps)
        return f"Start at {self.start}. Then {steps}. Reduce modulo {MOD} after each operation."


def generate(skill: str, length: int, rng: random.Random) -> Task:
    ops = SKILLS[skill]
    steps = tuple((rng.choice(ops), rng.randrange(MOD)) for _ in range(length))
    return Task(rng.randrange(MOD), steps)


def sample(skill: str, length: int, split: str, rng: random.Random) -> Task:
    """Draw a task of the given skill and length that belongs to `split`."""
    if split not in SPLITS:
        raise ValueError(f"unknown split: {split}")
    while True:
        task = generate(skill, length, rng)
        if task.split() == split:
            return task


REWARDS = ("sparse", "positional", "local")


def step_credit(task: Task, answer: tuple[int, ...], kind: str) -> list[bool]:
    """Which steps of an answer earn credit.

    positional: the step matches the true trace at that position.
    local:      the step is a correct operation on the solver's own previous
                value, even if that previous value was already wrong.
    """
    if kind == "positional":
        return [a == t for a, t in zip(answer, task.trace())]
    previous = (task.start,) + tuple(answer[:-1])
    return [a == apply(op, p, k) for a, p, (op, k) in zip(answer, previous, task.steps)]


def reward(task: Task, answer: tuple[int, ...], kind: str = "positional", exact_weight: float = 0.7) -> float:
    """Exact match, optionally blended with per-step credit.

        R = exact_weight * R_exact + (1 - exact_weight) * R_steps

    "sparse" is all or nothing. "positional" and "local" add partial credit and
    differ in how a step is judged (see step_credit).
    """
    if kind not in REWARDS:
        raise ValueError(f"unknown reward: {kind}")
    if len(answer) != len(task.steps):
        return 0.0
    exact = float(tuple(answer) == task.trace())
    if kind == "sparse":
        return exact
    credit = step_credit(task, answer, kind)
    return exact_weight * exact + (1.0 - exact_weight) * sum(credit) / len(credit)
