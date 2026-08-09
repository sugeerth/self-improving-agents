"""A scripted stand-in for the Messages API, for testing the harness.

The harness takes its client by injection, so the whole tool-use loop can
be driven here with no network and no API key: the same code path that
would talk to Claude, talking to a script instead.

The shapes mirror the real API deliberately — `content` blocks with
`.type`, `stop_reason`, `usage.input_tokens` — so a test that passes here
is exercising the branching the real API would trigger, not a
convenient simplification of it.
"""

from __future__ import annotations

import copy

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class FakeTextBlock:
    text: str
    type: str = "text"


@dataclass
class FakeToolUseBlock:
    name: str
    input: dict
    id: str = "toolu_fake"
    type: str = "tool_use"


@dataclass
class FakeUsage:
    input_tokens: int = 100
    output_tokens: int = 50
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


@dataclass
class FakeStopDetails:
    category: str | None = None
    type: str = "refusal"


@dataclass
class FakeResponse:
    content: list = field(default_factory=list)
    stop_reason: str = "end_turn"
    usage: FakeUsage = field(default_factory=FakeUsage)
    stop_details: FakeStopDetails | None = None
    model: str = "claude-opus-5"


def text_response(text: str, **usage: int) -> FakeResponse:
    return FakeResponse(content=[FakeTextBlock(text=text)], usage=FakeUsage(**usage))


def tool_response(name: str, payload: dict, block_id: str = "toolu_1",
                  preamble: str = "") -> FakeResponse:
    blocks: list[Any] = []
    if preamble:
        blocks.append(FakeTextBlock(text=preamble))
    blocks.append(FakeToolUseBlock(name=name, input=payload, id=block_id))
    return FakeResponse(content=blocks, stop_reason="tool_use")


def parallel_tool_response(calls: list[tuple[str, dict]]) -> FakeResponse:
    """One assistant turn requesting several tools at once."""
    return FakeResponse(
        content=[
            FakeToolUseBlock(name=name, input=payload, id=f"toolu_{i}")
            for i, (name, payload) in enumerate(calls)
        ],
        stop_reason="tool_use",
    )


def refusal_response(category: str = "cyber") -> FakeResponse:
    return FakeResponse(
        content=[], stop_reason="refusal",
        stop_details=FakeStopDetails(category=category),
    )


def pause_response(text: str = "working...") -> FakeResponse:
    return FakeResponse(content=[FakeTextBlock(text=text)], stop_reason="pause_turn")


def truncated_response(text: str) -> FakeResponse:
    return FakeResponse(content=[FakeTextBlock(text=text)], stop_reason="max_tokens")


class FakeMessages:
    def __init__(self, owner: "FakeClient"):
        self.owner = owner

    def create(self, **kwargs: Any) -> FakeResponse:
        # Snapshot the payload. The loop mutates its `messages` list in
        # place, and a real client serializes at call time — recording the
        # live reference would make every logged request show the final
        # state, which silently breaks any assertion about what was sent
        # on turn N.
        self.owner.requests.append(copy.deepcopy(kwargs))
        if self.owner.raises is not None:
            error = self.owner.raises
            if self.owner.raise_once:
                self.owner.raises = None
            raise error
        if callable(self.owner.script):
            return self.owner.script(kwargs, len(self.owner.requests) - 1)
        index = min(len(self.owner.requests) - 1, len(self.owner.script) - 1)
        return self.owner.script[index]


class FakeClient:
    """Client stub: `client.messages.create(**kwargs) -> FakeResponse`.

    `script` is either a list of responses (consumed in order, last one
    repeating) or a callable `(kwargs, call_index) -> FakeResponse` for
    tests that need to branch on what the harness actually sent.
    """

    def __init__(
        self,
        script: list[FakeResponse] | Callable[[dict, int], FakeResponse] | None = None,
        raises: Exception | None = None,
        raise_once: bool = False,
    ):
        self.script = script if script is not None else [text_response("ok")]
        self.raises = raises
        self.raise_once = raise_once
        self.requests: list[dict] = []
        self.messages = FakeMessages(self)

    # -- assertions helpers ---------------------------------------------

    @property
    def call_count(self) -> int:
        return len(self.requests)

    def last_messages(self) -> list[dict]:
        return self.requests[-1]["messages"] if self.requests else []

    def tool_result_turns(self) -> list[list[dict]]:
        """Every distinct user turn that carried tool_result blocks.

        Read from the fullest conversation recorded, not summed across
        requests: history accumulates, so each turn appears in every
        later request and counting them all would multiply-count it.
        """
        if not self.requests:
            return []
        fullest = max(self.requests, key=lambda r: len(r.get("messages", [])))
        turns = []
        for message in fullest.get("messages", []):
            content = message.get("content")
            if message.get("role") == "user" and isinstance(content, list):
                blocks = [
                    b for b in content
                    if isinstance(b, dict) and b.get("type") == "tool_result"
                ]
                if blocks:
                    turns.append(blocks)
        return turns
