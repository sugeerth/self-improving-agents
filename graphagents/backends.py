"""Pluggable execution backends for agents.

Two backends ship with the framework:

- MockBackend: deterministic, dependency-free. Simulates an agent with a
  per-task-type skill level so the self-improvement loop can be demonstrated
  and tested without any API key.
- AnthropicBackend: real LLM execution via the Anthropic SDK (optional
  dependency; `pip install anthropic` and set ANTHROPIC_API_KEY).
"""

from __future__ import annotations

import hashlib
from typing import Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from .agent import Message, Task


class Backend(Protocol):
    """Anything that can turn (system prompt, task, history) into text."""

    def complete(self, system_prompt: str, task: "Task", history: list["Message"]) -> str:
        ...


class MockBackend:
    """A deterministic simulated backend.

    `skills` maps task_type -> skill in [0, 1]. The produced output embeds
    the skill contribution so a mock evaluator can score runs. Determinism
    comes from hashing the inputs — no randomness, so tests are stable.
    """

    def __init__(
        self,
        skills: dict[str, float] | None = None,
        default_skill: float = 0.3,
        cost_per_call: float = 0.0,
    ):
        self.skills = skills or {}
        self.default_skill = default_skill
        self.cost_per_call = cost_per_call

    def skill_for(self, task_type: str) -> float:
        return self.skills.get(task_type, self.default_skill)

    def complete(self, system_prompt: str, task: "Task", history: list["Message"]) -> str:
        skill = self.skill_for(task.task_type)
        digest = hashlib.sha256(
            (system_prompt + task.prompt + str(len(history))).encode()
        ).hexdigest()[:8]
        return f"[skill={skill:.2f}|{digest}] contribution to: {task.prompt[:60]}"

    # ---- evolution hooks (see graphagents.evolution) -------------------

    def mutate(self, rng) -> dict:
        """Jitter skills; returns an undo token for `revert`."""
        undo = {"skills": dict(self.skills), "default_skill": self.default_skill}
        for task_type in list(self.skills):
            self.skills[task_type] = min(
                1.0, max(0.0, self.skills[task_type] + rng.uniform(-0.15, 0.15))
            )
        self.default_skill = min(
            1.0, max(0.0, self.default_skill + rng.uniform(-0.15, 0.15))
        )
        return undo

    def revert(self, undo: dict) -> None:
        self.skills = dict(undo["skills"])
        self.default_skill = undo["default_skill"]

    def clone(self) -> "MockBackend":
        return MockBackend(dict(self.skills), self.default_skill, self.cost_per_call)


class AnthropicBackend:
    """Real LLM backend using the Anthropic API.

    Requires the `anthropic` package and credentials in the environment
    (ANTHROPIC_API_KEY, or an `ant auth login` profile).
    """

    def __init__(
        self, model: str = "claude-opus-5", max_tokens: int = 1024, cost_per_call: float = 1.0
    ):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.cost_per_call = cost_per_call  # relative cost unit for cost-aware routing

    def complete(self, system_prompt: str, task: "Task", history: list["Message"]) -> str:
        context = "\n\n".join(f"[{m.sender}]: {m.content}" for m in history[-6:])
        user_content = (
            f"Task ({task.task_type}): {task.prompt}\n\n"
            + (f"Prior agent contributions:\n{context}\n\n" if context else "")
            + "Provide your contribution based on your role. Be concise."
        )
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_content}],
        )
        return next((b.text for b in response.content if b.type == "text"), "")
