"""The execution harness: what actually happens when an agent runs.

Everything else in this framework decides *which* agent handles a task.
This module is the part that then has to survive contact with a real
model: tool calls, partial failures, token budgets, unbounded history,
and the many ways `stop_reason` is not `"end_turn"`.

What it provides:

- `Tool` + a real tool-use loop. An agent can call tools, get results,
  and keep going until it produces an answer — the loop the Messages API
  actually requires, including parallel tool calls returned in a single
  user message (splitting them trains the model out of parallel calls).
- **Failure containment.** A raising tool, a timed-out call, an API error,
  or a refusal never propagates out of `handle()`. It comes back as a
  `Message` flagged `failed`, which means a broken agent scores badly
  instead of crashing the run — and because the graph learns from reward,
  it then *routes around* that agent on its own. Robustness and learning
  turn out to be the same mechanism here.
- **Real accounting.** Tokens and dollars come from `response.usage` and a
  per-model price table, not a hand-set constant, so `cost_penalized`
  rewards optimize actual spend.
- **Budgets.** A hard ceiling on tokens, dollars, or tool calls, enforced
  before each model request rather than discovered afterwards.
- **Context management.** History is trimmed to a character budget,
  keeping the earliest and most recent turns, so a long graph run does not
  quietly grow its prompt until it 400s.
- **Observability.** Every step emits a structured `HarnessEvent`.

The client is injected, so the loop is exercised end-to-end in tests
against a transport that mimics the Messages API wire shape, with no
network and no API key.

Note on the manual loop: the SDK's beta `tool_runner` is the usual
recommendation, and it is the right default for application code. This is
library code that needs per-turn budget gating and usage accounting and
should not put a beta surface in its users' dependency path, which is the
documented carve-out for writing the loop by hand.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .agent import Message, Task

# $ per million tokens: (input, output). Cache reads bill at ~0.1x input,
# cache writes at ~1.25x.
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-sonnet-5": (3.0, 15.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
}
DEFAULT_MODEL = "claude-opus-5"


class BudgetExceeded(RuntimeError):
    """Raised internally when a run hits its ceiling; contained by the harness."""


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@dataclass
class Tool:
    """A tool an agent may call.

    `handler` receives the parsed input dict and returns a string. Raising
    is fine and expected — the harness converts it into an `is_error`
    tool result so the model can recover, which is what the API wants.
    """

    name: str
    description: str
    input_schema: dict
    handler: Callable[[dict], str]

    def spec(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }

    def run(self, payload: dict) -> tuple[str, bool]:
        """Execute; returns (result_text, is_error)."""
        try:
            return str(self.handler(payload)), False
        except Exception as exc:                      # noqa: BLE001 - contained by design
            return f"{type(exc).__name__}: {exc}", True


# ---------------------------------------------------------------------------
# Accounting
# ---------------------------------------------------------------------------


@dataclass
class Usage:
    """Token and dollar accounting, summed over every request in a run."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    requests: int = 0
    tool_calls: int = 0
    cost: float = 0.0

    def add_response(self, usage: Any, model: str) -> None:
        price_in, price_out = MODEL_PRICES.get(model, (0.0, 0.0))
        raw_in = int(getattr(usage, "input_tokens", 0) or 0)
        raw_out = int(getattr(usage, "output_tokens", 0) or 0)
        cache_read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        cache_write = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)

        self.input_tokens += raw_in
        self.output_tokens += raw_out
        self.cache_read_tokens += cache_read
        self.cache_write_tokens += cache_write
        self.requests += 1
        self.cost += (
            raw_in * price_in
            + cache_read * price_in * 0.1
            + cache_write * price_in * 1.25
            + raw_out * price_out
        ) / 1_000_000

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )

    def merge(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.requests += other.requests
        self.tool_calls += other.tool_calls
        self.cost += other.cost


@dataclass
class Budget:
    """Hard ceilings, checked *before* each model request.

    Checking beforehand is the point: discovering an overrun afterwards
    means you already paid for it.
    """

    max_cost: float | None = None
    max_tokens: int | None = None
    max_tool_calls: int | None = None

    def check(self, usage: Usage) -> None:
        if self.max_cost is not None and usage.cost >= self.max_cost:
            raise BudgetExceeded(f"cost {usage.cost:.4f} >= limit {self.max_cost}")
        if self.max_tokens is not None and usage.total_tokens >= self.max_tokens:
            raise BudgetExceeded(
                f"tokens {usage.total_tokens} >= limit {self.max_tokens}"
            )
        if self.max_tool_calls is not None and usage.tool_calls >= self.max_tool_calls:
            raise BudgetExceeded(
                f"tool calls {usage.tool_calls} >= limit {self.max_tool_calls}"
            )


# ---------------------------------------------------------------------------
# Observability
# ---------------------------------------------------------------------------


@dataclass
class HarnessEvent:
    """One structured thing that happened, for logs or a trace UI."""

    kind: str          # request | response | tool_call | tool_result | error | stop
    agent: str
    detail: str = ""
    data: dict = field(default_factory=dict)
    at: float = field(default_factory=time.time)

    def __str__(self) -> str:
        return f"[{self.kind}] {self.agent}: {self.detail}"


class EventSink(Protocol):
    def __call__(self, event: HarnessEvent) -> None: ...


# ---------------------------------------------------------------------------
# Context management
# ---------------------------------------------------------------------------


def trim_history(
    messages: list[Message], max_chars: int = 12_000, keep_first: int = 1
) -> list[Message]:
    """Keep the earliest turns and as many recent ones as fit.

    The first turns usually carry the task framing and the most recent
    carry the state; the middle is the compressible part. Returns the
    original list untouched when it already fits.
    """
    if max_chars <= 0:
        return list(messages)
    total = sum(len(m.content) for m in messages)
    if total <= max_chars:
        return list(messages)

    head = messages[:keep_first]
    budget = max_chars - sum(len(m.content) for m in head)
    tail: list[Message] = []
    for message in reversed(messages[keep_first:]):
        if budget - len(message.content) < 0:
            break
        tail.append(message)
        budget -= len(message.content)
    tail.reverse()
    if not tail and len(messages) > keep_first:
        # Even one recent message does not fit: truncate the last one
        # rather than dropping the state entirely.
        last = messages[-1]
        tail = [Message(
            sender=last.sender,
            content=last.content[-max(0, max_chars // 2):],
            task_type=last.task_type,
            metadata={**last.metadata, "truncated": True},
        )]
    return head + tail


# ---------------------------------------------------------------------------
# The harness
# ---------------------------------------------------------------------------


class ToolCallingBackend:
    """An agent backend that runs a real tool-use loop against Claude.

    Pass `client=None` to construct `anthropic.Anthropic()` lazily, or
    inject any object exposing `messages.create(**kwargs)` — which is how
    the tests drive the whole loop without a network.
    """

    def __init__(
        self,
        tools: list[Tool] | None = None,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 16_000,
        system_prompt: str | None = None,
        client: Any = None,
        max_iterations: int = 8,
        max_history_chars: int = 12_000,
        budget: Budget | None = None,
        on_event: EventSink | None = None,
    ):
        self.tools = {tool.name: tool for tool in (tools or [])}
        self.model = model
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations
        self.max_history_chars = max_history_chars
        self.budget = budget or Budget()
        self.on_event = on_event
        self._client = client
        self.agent_name = "agent"      # set by Agent when this backend is adopted
        self.usage = Usage()
        self.last_usage = Usage()
        self.last_failed = False
        self.last_stop_reason: str | None = None

    # -- plumbing --------------------------------------------------------

    @property
    def client(self) -> Any:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    @property
    def cost_per_call(self) -> float:
        """Cost of the most recent `handle()` — read by the runtime's
        cost accounting, so `cost_penalized` rewards optimize real spend."""
        return self.last_usage.cost

    def _emit(self, kind: str, agent: str, detail: str = "", **data: Any) -> None:
        if self.on_event is not None:
            self.on_event(HarnessEvent(kind=kind, agent=agent, detail=detail, data=data))

    # -- prompt construction --------------------------------------------

    def _build_user_content(self, task: Task, history: list[Message]) -> str:
        trimmed = trim_history(history, self.max_history_chars)
        context = "\n\n".join(f"[{m.sender}]: {m.content}" for m in trimmed)
        parts = [f"Task ({task.task_type}): {task.prompt}"]
        if context:
            parts.append(f"Prior agent contributions:\n{context}")
        parts.append("Provide your contribution based on your role. Be concise.")
        return "\n\n".join(parts)

    def _request(self, system: str, messages: list[dict]) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": messages,
        }
        if self.tools:
            kwargs["tools"] = [tool.spec() for tool in self.tools.values()]
        return self.client.messages.create(**kwargs)

    # -- the loop --------------------------------------------------------

    def handle(self, task: Task, history: list[Message]) -> Message:
        """Run the agent. Never raises: failures come back flagged."""
        agent_name = self.agent_name
        system = self.system_prompt or "You are a helpful agent."
        messages: list[dict] = [
            {"role": "user", "content": self._build_user_content(task, history)}
        ]
        self.last_usage = Usage()
        self.last_failed = False
        self.last_stop_reason = None
        text_parts: list[str] = []

        try:
            for iteration in range(self.max_iterations):
                # Budget is checked before spending, not after.
                self.budget.check(self.usage)
                self._emit("request", agent_name, f"iteration {iteration}",
                           messages=len(messages))
                response = self._request(system, messages)

                usage = getattr(response, "usage", None)
                if usage is not None:
                    self.usage.add_response(usage, self.model)
                    self.last_usage.add_response(usage, self.model)

                stop_reason = getattr(response, "stop_reason", None)
                self.last_stop_reason = stop_reason
                content = list(getattr(response, "content", []) or [])
                self._emit("response", agent_name, str(stop_reason),
                           blocks=len(content))

                # A refusal carries no usable content — check before reading it.
                if stop_reason == "refusal":
                    self.last_failed = True
                    details = getattr(response, "stop_details", None)
                    category = getattr(details, "category", None) if details else None
                    self._emit("stop", agent_name, "refusal", category=category)
                    return self._message(
                        agent_name, task,
                        f"[refused{f': {category}' if category else ''}]",
                        failed=True,
                    )

                for block in content:
                    if getattr(block, "type", None) == "text":
                        text_parts.append(block.text)

                # A long server-tool turn can pause; resend to continue.
                if stop_reason == "pause_turn":
                    messages.append({"role": "assistant", "content": content})
                    continue

                if stop_reason != "tool_use":
                    if stop_reason == "max_tokens":
                        self._emit("stop", agent_name, "max_tokens (truncated)")
                    break

                tool_uses = [b for b in content if getattr(b, "type", None) == "tool_use"]
                messages.append({"role": "assistant", "content": content})

                # Every tool_use needs a matching tool_result, and they all
                # go back in ONE user message — splitting them across
                # messages teaches the model to stop calling tools in
                # parallel.
                results = []
                for block in tool_uses:
                    tool = self.tools.get(block.name)
                    payload = block.input if isinstance(block.input, dict) else {}
                    self._emit("tool_call", agent_name, block.name, input=payload)
                    if tool is None:
                        text, is_error = f"No such tool: {block.name}", True
                    else:
                        text, is_error = tool.run(payload)
                    self.usage.tool_calls += 1
                    self.last_usage.tool_calls += 1
                    self._emit("tool_result", agent_name, block.name,
                               is_error=is_error, chars=len(text))
                    results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": text,
                        "is_error": is_error,
                    })
                messages.append({"role": "user", "content": results})
            else:
                self._emit("stop", agent_name, "max_iterations reached")

        except BudgetExceeded as exc:
            self.last_failed = True
            self._emit("error", agent_name, f"budget: {exc}")
            return self._message(
                agent_name, task, f"[budget exceeded: {exc}]",
                failed=True, partial="\n".join(text_parts),
            )
        except Exception as exc:                      # noqa: BLE001 - contained by design
            # Containment is the whole point: a broken agent must score
            # badly, not take down the graph run.
            self.last_failed = True
            self._emit("error", agent_name, f"{type(exc).__name__}: {exc}")
            return self._message(
                agent_name, task, f"[error: {type(exc).__name__}: {exc}]",
                failed=True, partial="\n".join(text_parts),
            )

        return self._message(agent_name, task, "\n".join(text_parts).strip())

    def _message(
        self, agent_name: str, task: Task, content: str,
        failed: bool = False, partial: str = "",
    ) -> Message:
        return Message(
            sender=agent_name,
            content=content,
            task_type=task.task_type,
            metadata={
                "failed": failed,
                "stop_reason": self.last_stop_reason,
                "cost": self.last_usage.cost,
                "tokens": self.last_usage.total_tokens,
                "tool_calls": self.last_usage.tool_calls,
                **({"partial": partial} if partial else {}),
            },
        )


def make_tool(name: str, description: str, handler: Callable[[dict], str], **properties) -> Tool:
    """Convenience builder: `make_tool("add", "...", fn, a={"type":"number"})`."""
    return Tool(
        name=name,
        description=description,
        input_schema={
            "type": "object",
            "properties": properties,
            "required": list(properties),
        },
        handler=handler,
    )


def json_tool_result(value: Any) -> str:
    """Serialize a tool result deterministically (sorted keys)."""
    return json.dumps(value, sort_keys=True, default=str)
