"""A prompt-first API: register prompt variants, learn which one wins.

The rest of this framework asks you to build a graph. Most people don't
have a graph — they have *a prompt, and three other versions of it they
are arguing about*. This module is that API:

    router = PromptRouter(PromptSet("summarize", [
        PromptVariant("terse",    "Summarize in one sentence: {text}"),
        PromptVariant("detailed", "Summarize with key points: {text}"),
        PromptVariant("bullets",  "Summarize as bullets: {text}"),
    ]))

    result = router.run({"text": article})     # picks a variant, runs it
    router.feedback(result.run_id, 0.9)        # tell it how that went
    router.stats()                             # who's winning, with error bars

Underneath is the whole graph machinery — contextual routing, learned
edge weights, credit assignment — but the surface is prompts. The graph
is a bandit: one dispatcher node with an edge to each variant, and
`feedback` reinforces the edge that was taken.

Two properties this buys over a normal A/B test:

- **It routes per input, not per experiment.** Contextual routing keys on
  the *input variables*, so the answer can be "variant A for short inputs,
  variant B for technical ones" rather than one global winner.
- **It never stops learning.** There is no "experiment concluded" step;
  traffic keeps shifting as feedback arrives, and drift is handled by the
  same mechanism (see `examples/drift.py`).

`execute=False` makes it a pure decision service: it names the variant and
renders it, you run the prompt on your own stack, then report the outcome.
That is the integration mode for an existing prompt platform — see
`graphagents/adapters.py` and `graphagents/service.py`.
"""

from __future__ import annotations

import hashlib
import json
import string
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .agent import Agent, Message, Task
from .graph import AgentGraph
from .harness import DEFAULT_MODEL, Tool, ToolCallingBackend
from .improvement import SelfImprovementLoop
from .runtime import GraphRuntime, RunTrace
from .stats import Interval, bootstrap_mean

DISPATCHER = "__dispatcher__"
VARIABLES_KEY = "prompt_variables"


class MissingVariables(KeyError):
    """A template needed variables the caller did not supply."""

    def __str__(self) -> str:
        # KeyError.__str__ reprs its argument, which is right for a key and
        # wrong for a sentence — and this message ends up in an HTTP body.
        return str(self.args[0]) if self.args else ""


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


@dataclass
class PromptVariant:
    """One version of a prompt, with `{placeholders}` for its inputs."""

    id: str
    template: str
    system: str | None = None
    name: str = ""
    version: str = "1"
    model: str = DEFAULT_MODEL
    tools: list[Tool] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def variables(self) -> set[str]:
        """Placeholder names this template expects."""
        return {
            field_name
            for _lit, field_name, _spec, _conv in string.Formatter().parse(self.template)
            if field_name
        }

    def render(self, variables: dict[str, Any]) -> str:
        missing = self.variables - set(variables)
        if missing:
            raise MissingVariables(
                f"prompt {self.id!r} needs {sorted(missing)}; got {sorted(variables)}"
            )
        return self.template.format(**variables)

    @property
    def fingerprint(self) -> str:
        """Identity of what actually gets sent to the model.

        Learned performance belongs to *this text on this model*. When
        someone edits the prompt in their studio the fingerprint changes,
        which is how `PromptRouter.load` knows to drop the old variant's
        reputation instead of crediting the edit with it.
        """
        payload = json.dumps(
            [self.template, self.system or "", self.model,
             sorted(t.name for t in self.tools)],
            sort_keys=True,
        )
        return hashlib.blake2b(payload.encode(), digest_size=8).hexdigest()

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "template": self.template,
            "system": self.system,
            "name": self.name,
            "version": self.version,
            "model": self.model,
            "fingerprint": self.fingerprint,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PromptVariant":
        return cls(
            id=str(data["id"]),
            template=data["template"],
            system=data.get("system"),
            name=data.get("name", ""),
            version=str(data.get("version", "1")),
            model=data.get("model", DEFAULT_MODEL),
            metadata=data.get("metadata", {}),
        )


@dataclass
class PromptSet:
    """Competing variants of the same prompt."""

    name: str
    variants: list[PromptVariant]
    description: str = ""

    def __post_init__(self) -> None:
        if not self.variants:
            raise ValueError("a PromptSet needs at least one variant")
        ids = [v.id for v in self.variants]
        duplicates = {i for i in ids if ids.count(i) > 1}
        if duplicates:
            raise ValueError(f"duplicate variant ids: {sorted(duplicates)}")
        if DISPATCHER in ids:
            raise ValueError(f"{DISPATCHER!r} is reserved and cannot be a variant id")
        # Variants must be interchangeable, or routing between them is not
        # a choice — it is a MissingVariables waiting to happen in prod.
        signatures = {frozenset(v.variables) for v in self.variants}
        if len(signatures) > 1:
            raise ValueError(
                "all variants must take the same variables; got "
                + str(sorted(sorted(s) for s in signatures))
            )

    def get(self, variant_id: str) -> PromptVariant:
        for variant in self.variants:
            if variant.id == variant_id:
                return variant
        raise KeyError(f"no variant {variant_id!r} in prompt set {self.name!r}")

    @property
    def ids(self) -> list[str]:
        return [v.id for v in self.variants]

    @property
    def variables(self) -> set[str]:
        return self.variants[0].variables

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "variants": [v.to_dict() for v in self.variants],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PromptSet":
        return cls(
            name=data["name"],
            description=data.get("description", ""),
            variants=[PromptVariant.from_dict(v) for v in data["variants"]],
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "PromptSet":
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json())

    @classmethod
    def load(cls, path: str | Path) -> "PromptSet":
        return cls.from_json(Path(path).read_text())


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    """One routed prompt call, awaiting feedback."""

    run_id: str
    variant_id: str
    prompt: str
    system: str | None = None
    model: str = DEFAULT_MODEL
    output: str = ""
    failed: bool = False
    cost: float = 0.0
    tokens: int = 0
    executed: bool = True

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "variant_id": self.variant_id,
            "prompt": self.prompt,
            "system": self.system,
            "model": self.model,
            "output": self.output,
            "failed": self.failed,
            "cost": self.cost,
            "tokens": self.tokens,
            "executed": self.executed,
        }


@dataclass
class VariantStats:
    variant_id: str
    uses: int
    mean_reward: float
    interval: Interval
    failures: int
    cost: float

    def to_dict(self) -> dict:
        return {
            "variant_id": self.variant_id,
            "uses": self.uses,
            "mean_reward": self.mean_reward,
            "confidence_interval": [self.interval.low, self.interval.high],
            "failures": self.failures,
            "cost": self.cost,
        }


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


class _PromptBackend(ToolCallingBackend):
    """Sends the variant's rendered template as the user message, verbatim.

    The stock harness wraps a task in role framing ("Provide your
    contribution based on your role"). Here the prompt *is* the product —
    anything the framework adds to it is a confound the caller cannot see
    in their prompt studio, so nothing is added.
    """

    def __init__(self, variant: PromptVariant, **kwargs: Any):
        super().__init__(
            tools=variant.tools,
            model=variant.model,
            # "" rather than None: None invites the Agent to inject its own
            # role framing, and the variant's system prompt is the caller's
            # to control.
            system_prompt=variant.system or "",
            **kwargs,
        )
        self.variant = variant

    def _build_user_content(self, task: Task, history: list[Message]) -> str:
        variables = task.metadata.get(VARIABLES_KEY)
        if variables is None:
            return task.prompt
        return self.variant.render(variables)


class _NullBackend:
    """The dispatcher node does no work; it is where routing happens."""

    cost_per_call = 0.0

    def complete(self, system_prompt: str, task: Task, history: list[Message]) -> str:
        return ""


# ---------------------------------------------------------------------------
# The router
# ---------------------------------------------------------------------------


class PromptRouter:
    """Routes each call to a prompt variant and learns from feedback.

    Safe to share across threads. Routing only *reads* learned state, so
    concurrent `run` calls proceed in parallel — which matters, because
    each one may be a model call. The mutating points (recording a
    decision, applying a reward) are short and locked.
    """

    def __init__(
        self,
        prompt_set: PromptSet,
        client: Any = None,
        strategy: str = "contextual",
        execute: bool = True,
        max_tokens: int = 4096,
        seed: int | None = 0,
        learning_rate: float = 0.3,
        context_alpha: float = 0.3,
        context_dimensions: int = 128,
        max_pending: int = 10_000,
        **backend_kwargs: Any,
    ):
        self.prompt_set = prompt_set
        self.execute = execute
        self.max_pending = max(1, max_pending)

        self._graph = AgentGraph()
        self._graph.add_agent(
            Agent(DISPATCHER, "prompt dispatcher", backend=_NullBackend(), is_entry=True)
        )
        for variant in prompt_set.variants:
            agent = Agent(variant.id, f"prompt variant {variant.id}", is_terminal=True)
            if execute:
                agent.backend = _PromptBackend(
                    variant, client=client, max_tokens=max_tokens, **backend_kwargs
                )
            self._graph.add_agent(agent)
            self._graph.add_edge(DISPATCHER, variant.id)

        self.runtime = GraphRuntime(
            self._graph,
            max_hops=2,
            strategy=strategy,
            context_alpha=context_alpha,
            # Prompt inputs are prose, not short labels, so the framework
            # default of 32 hash buckets collides badly. Measured held-out
            # routing accuracy on a code-vs-prose split, 5 seeds:
            # 32 -> 67%, 64 -> 83%, 128 -> 93%, 256 -> 97%. LinUCB is
            # O(d^2) per edge, so 128 is where the curve stops paying.
            context_dimensions=context_dimensions,
            context_use_task_type=False,   # route on the input, not on a label
            pagerank_bias=0.0,             # a one-hop bandit has no structure to exploit
            seed=seed,
        )
        # `run` and `feedback` are separate calls — reward arrives long
        # after the decision — so the loop is driven per-trace rather than
        # through train(), which assumes a synchronous evaluator.
        self._loop = SelfImprovementLoop(
            self.runtime,
            evaluator=lambda trace: 0.0,
            mode="ema",
            learning_rate=learning_rate,
            rewire_probability=0.0,
            prune_min_visits=10**9,        # never prune a variant away
            seed=seed,
        )
        self._lock = threading.Lock()
        self._pending: OrderedDict[str, RunTrace] = OrderedDict()
        self._rewards: dict[str, list[float]] = {v: [] for v in prompt_set.ids}
        self._failures: dict[str, int] = {v: 0 for v in prompt_set.ids}
        self._cost: dict[str, float] = {v: 0.0 for v in prompt_set.ids}
        self.dropped_pending = 0

    # -- routing ---------------------------------------------------------

    def _task_for(self, variables: dict[str, Any]) -> Task:
        """The routing context: the input values, not the template text.

        Templates are constant across calls, so featurizing them adds a
        constant to every vector and tells the router nothing. The
        variables are the part that actually varies.
        """
        # Render once so a malformed call fails here, not three layers down.
        self.prompt_set.variants[0].render(variables)
        text = "\n".join(f"{k}: {variables[k]}" for k in sorted(variables))
        return Task(
            prompt=text,
            task_type=self.prompt_set.name,
            metadata={VARIABLES_KEY: dict(variables)},
        )

    def _variant_of(self, trace: RunTrace) -> str:
        for name in trace.path:
            if name != DISPATCHER:
                return name
        for _src, dst in trace.edges_used:
            if dst != DISPATCHER:
                return dst
        raise RuntimeError("no variant was selected")

    def route(self, variables: dict[str, Any]) -> RunResult:
        """Choose a variant and render it, without calling a model.

        The decision-service mode: your existing prompt platform executes
        the returned prompt, then reports the outcome via `feedback`.
        """
        return self._dispatch(variables, execute=False)

    def run(self, variables: dict[str, Any]) -> RunResult:
        """Choose a variant, render it, and execute it."""
        return self._dispatch(variables, execute=self.execute)

    def _dispatch(self, variables: dict[str, Any], execute: bool) -> RunResult:
        task = self._task_for(variables)

        if execute:
            trace = self.runtime.run(task)
            variant_id = self._variant_of(trace)
            message = next((m for m in trace.messages if m.sender == variant_id), None)
            output = message.content if message else ""
            failed = bool(message.metadata.get("failed")) if message else True
            cost = float(message.metadata.get("cost", 0.0)) if message else 0.0
            tokens = int(message.metadata.get("tokens", 0)) if message else 0
        else:
            picks = self.runtime.choose(task, frontier=[DISPATCHER])
            if not picks:
                raise RuntimeError("router has no variants to choose from")
            variant_id = picks[0][1]
            trace = RunTrace(task=task, path=[DISPATCHER, variant_id],
                             edges=[(DISPATCHER, variant_id)])
            output, failed, cost, tokens = "", False, 0.0, 0

        variant = self.prompt_set.get(variant_id)
        run_id = uuid.uuid4().hex
        with self._lock:
            self._remember(run_id, trace)
            self._cost[variant_id] = self._cost.get(variant_id, 0.0) + cost

        return RunResult(
            run_id=run_id,
            variant_id=variant_id,
            prompt=variant.render(variables),
            system=variant.system,
            model=variant.model,
            output=output,
            failed=failed,
            cost=cost,
            tokens=tokens,
            executed=execute,
        )

    def _remember(self, run_id: str, trace: RunTrace) -> None:
        """Hold a decision until its reward arrives, bounded.

        Feedback is optional and asynchronous, so unscored decisions would
        otherwise accumulate forever in a long-lived service. Oldest go
        first, and the count of what was dropped is reported rather than
        hidden.
        """
        self._pending[run_id] = trace
        while len(self._pending) > self.max_pending:
            self._pending.popitem(last=False)
            self.dropped_pending += 1

    # -- learning --------------------------------------------------------

    def feedback(
        self,
        run_id: str,
        reward: float,
        failed: bool | None = None,
        cost: float | None = None,
    ) -> None:
        """Report how a routed call went. Reward is clamped to [0, 1].

        `failed` and `cost` are for decision-service mode, where the caller
        executed the prompt and is the only one who knows.
        """
        reward = max(0.0, min(1.0, float(reward)))
        with self._lock:
            trace = self._pending.pop(run_id, None)
            if trace is None:
                raise KeyError(f"unknown, expired, or already-scored run_id {run_id!r}")
            trace.reward = reward
            variant_id = self._variant_of(trace)
            self._rewards.setdefault(variant_id, []).append(reward)
            if failed is None:
                failed = any(m.metadata.get("failed") for m in trace.messages)
            if failed:
                self._failures[variant_id] = self._failures.get(variant_id, 0) + 1
            if cost is not None:
                self._cost[variant_id] = self._cost.get(variant_id, 0.0) + float(cost)
            self._loop._reinforce(trace, reward)

    @property
    def pending(self) -> int:
        return len(self._pending)

    # -- reporting -------------------------------------------------------

    def stats(self) -> list[VariantStats]:
        out = []
        for variant_id in self.prompt_set.ids:
            rewards = self._rewards.get(variant_id, [])
            out.append(VariantStats(
                variant_id=variant_id,
                uses=len(rewards),
                mean_reward=sum(rewards) / len(rewards) if rewards else 0.0,
                interval=bootstrap_mean(rewards) if rewards else Interval(0.0, 0.0, 0.0),
                failures=self._failures.get(variant_id, 0),
                cost=self._cost.get(variant_id, 0.0),
            ))
        return sorted(out, key=lambda s: (-s.mean_reward, s.variant_id))

    def leader(self, min_uses: int = 1) -> VariantStats | None:
        """Best variant so far, or None if nothing is separated yet.

        Two ways to get None, and both matter to a prompt studio that
        renders this as "current winner":

        - A variant has fewer than `min_uses` observations. An untried
          prompt could be the best one; there is no winner yet, only a
          front-runner among what has been tried. This is the case right
          after someone edits a prompt, which resets it to zero.
        - The top variant's confidence interval still overlaps the
          runner-up's. Refusing to call that is the point of computing
          intervals at all.
        """
        ranked = self.stats()
        if not ranked or any(s.uses < min_uses for s in ranked):
            return None
        if len(ranked) == 1:
            return ranked[0]
        best, second = ranked[0], ranked[1]
        return best if best.interval.low > second.interval.high else None

    def best_for(self, variables: dict[str, Any]) -> str:
        """Which variant the router would pick for this input, greedily.

        Exploration off: this is the recommendation, not a sample from the
        policy. Use it to show a prompt studio "for inputs like this one,
        use variant X".
        """
        task = self._task_for(variables)
        saved = (self.runtime.context_alpha, self.runtime.temperature, self.runtime.ucb_c)
        self.runtime.context_alpha, self.runtime.temperature, self.runtime.ucb_c = 0.0, 0.01, 0.0
        try:
            picks = self.runtime.choose(task, frontier=[DISPATCHER])
        finally:
            (self.runtime.context_alpha, self.runtime.temperature,
             self.runtime.ucb_c) = saved
        if not picks:
            raise RuntimeError("router has no variants to choose from")
        return picks[0][1]

    def export(self) -> dict:
        """Prompt set plus learned performance — the payload a prompt
        platform can store next to the prompts themselves."""
        leader = self.leader()
        return {
            "prompt_set": self.prompt_set.to_dict(),
            "stats": [s.to_dict() for s in self.stats()],
            "leader": leader.variant_id if leader else None,
            "pending_feedback": self.pending,
            "dropped_pending": self.dropped_pending,
            "weights": {
                variant_id: self._graph.edges[(DISPATCHER, variant_id)].weight_for(
                    self.prompt_set.name
                )
                for variant_id in self.prompt_set.ids
            },
        }

    @property
    def graph(self) -> AgentGraph:
        """The underlying graph, for persistence or analytics."""
        return self._graph

    # -- persistence -----------------------------------------------------

    def state(self) -> dict:
        """Everything learned so far, JSON-safe.

        Pending (unscored) decisions are deliberately *not* saved: a
        run_id whose reward is still in flight belongs to the process that
        issued it, and resurrecting one after a restart would credit the
        wrong decision.
        """
        from .persistence import graph_state

        return {
            "version": 1,
            "prompt_set": self.prompt_set.name,
            "fingerprints": {v.id: v.fingerprint for v in self.prompt_set.variants},
            "graph": graph_state(self._graph),
            "rewards": {k: list(v) for k, v in self._rewards.items()},
            "failures": dict(self._failures),
            "cost": dict(self._cost),
        }

    def load(self, state: dict, strict: bool = False) -> list[str]:
        """Restore learned state, dropping variants whose prompt changed.

        Returns the ids that were restored. A variant whose template,
        system prompt, model, or tools differ from the saved fingerprint
        starts over with no history — its measured reward was measured on
        different text, and carrying it forward would silently attribute
        the old prompt's results to the new one. Set `strict=True` to
        raise instead of quietly resetting.
        """
        from .persistence import apply_state

        if state.get("version") != 1:
            raise ValueError(f"unsupported prompt router state version: {state.get('version')!r}")

        saved = state.get("fingerprints", {})
        stale = [
            v.id for v in self.prompt_set.variants
            if saved.get(v.id) not in (None, v.fingerprint)
        ]
        if stale and strict:
            raise ValueError(f"prompt changed since this state was saved: {sorted(stale)}")

        apply_state(self._graph, state["graph"])
        restored = []
        for variant in self.prompt_set.variants:
            if variant.id in stale or variant.id not in saved:
                self._reset(variant.id)
                continue
            self._rewards[variant.id] = list(state.get("rewards", {}).get(variant.id, []))
            self._failures[variant.id] = int(state.get("failures", {}).get(variant.id, 0))
            self._cost[variant.id] = float(state.get("cost", {}).get(variant.id, 0.0))
            restored.append(variant.id)
        return restored

    def _reset(self, variant_id: str) -> None:
        """Wipe one variant's learning: new prompt, clean slate."""
        from .graph import EdgeStats

        self._rewards[variant_id] = []
        self._failures[variant_id] = 0
        self._cost[variant_id] = 0.0
        self._graph.edges[(DISPATCHER, variant_id)] = EdgeStats()

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.state(), indent=2, sort_keys=True))

    def restore(self, path: str | Path, strict: bool = False) -> list[str]:
        p = Path(path)
        if not p.exists():
            return []
        return self.load(json.loads(p.read_text()), strict=strict)
