"""Core agent primitives: Task, Message, Agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Task:
    """A unit of work that flows through the agent graph."""

    prompt: str
    task_type: str = "general"
    metadata: dict = field(default_factory=dict)


@dataclass
class Message:
    """A message produced by an agent while handling a task."""

    sender: str
    content: str
    task_type: str = "general"
    metadata: dict = field(default_factory=dict)


class Agent:
    """A node in the agent graph.

    An agent has a name, a role, a system prompt, and a backend that
    produces its output. Agents are deliberately minimal — orchestration,
    routing, and memory live in the graph layer, not here.
    """

    def __init__(
        self,
        name: str,
        role: str,
        system_prompt: str = "",
        backend: Optional["Backend"] = None,
        is_entry: bool = False,
        is_terminal: bool = False,
    ):
        from .backends import Backend, MockBackend

        self.name = name
        self.role = role
        self.system_prompt = system_prompt or f"You are {name}, a {role}."
        self.backend: Backend = backend or MockBackend()
        self.is_entry = is_entry
        self.is_terminal = is_terminal
        self._adopt_backend()

    def _adopt_backend(self) -> None:
        """Let a rich backend know who it is speaking for."""
        if hasattr(self.backend, "agent_name"):
            self.backend.agent_name = self.name
        if getattr(self.backend, "system_prompt", "sentinel") is None:
            self.backend.system_prompt = self.system_prompt

    def handle(self, task: Task, history: list[Message]) -> Message:
        """Process a task given the message history so far and emit a message.

        Two backend shapes are supported. A simple one implements
        `complete(...) -> str`. A rich one (see `harness.ToolCallingBackend`)
        implements `handle(...) -> Message`, so it can attach metadata the
        rest of the system reads — notably `failed`, which turns an agent
        that errored into low reward rather than a crashed run.
        """
        self._adopt_backend()
        if hasattr(self.backend, "handle"):
            message = self.backend.handle(task, history)
            if message.sender != self.name:
                message = Message(
                    sender=self.name,
                    content=message.content,
                    task_type=message.task_type,
                    metadata=message.metadata,
                )
            return message

        content = self.backend.complete(
            system_prompt=self.system_prompt,
            task=task,
            history=history,
        )
        return Message(sender=self.name, content=content, task_type=task.task_type)

    def __repr__(self) -> str:
        return f"Agent({self.name!r}, role={self.role!r})"
