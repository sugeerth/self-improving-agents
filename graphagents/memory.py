"""Experience memory: the graph remembers what worked.

Every completed run is recorded. The runtime can then *replay* a known-good
path for a task type instead of exploring — exploitation backed by memory,
orthogonal to the edge-weight learning. This is the graph-level analog of
an agent keeping notes about which approaches succeeded.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .runtime import RunTrace


@dataclass
class Experience:
    task_type: str
    path: tuple[str, ...]
    reward: float


@dataclass
class ExperienceStore:
    """Ring-buffer store of past runs with best-path lookup."""

    capacity: int = 500
    experiences: list[Experience] = field(default_factory=list)

    def record(self, trace: RunTrace) -> None:
        if trace.reward is None or not trace.path:
            return
        self.experiences.append(
            Experience(trace.task.task_type, tuple(trace.path), trace.reward)
        )
        if len(self.experiences) > self.capacity:
            self.experiences = self.experiences[-self.capacity:]

    def best_path(self, task_type: str, min_reward: float = 0.0) -> tuple[str, ...] | None:
        """Highest-reward path recorded for this task type, if any qualifies."""
        best: Experience | None = None
        for exp in self.experiences:
            if exp.task_type != task_type or exp.reward < min_reward:
                continue
            if best is None or exp.reward > best.reward:
                best = exp
        return best.path if best else None

    def mean_reward(self, task_type: str | None = None) -> float:
        pool = [
            e.reward for e in self.experiences
            if task_type is None or e.task_type == task_type
        ]
        return sum(pool) / len(pool) if pool else 0.0

    def __len__(self) -> int:
        return len(self.experiences)
