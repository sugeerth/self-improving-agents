"""graphagents — a bare-bones agent framework with a graph intelligence layer.

Agents are nodes in a weighted directed graph. Tasks flow along edges,
routing decisions use graph algorithms (PageRank-weighted softmax routing),
and a self-improvement loop reinforces edges that produce good outcomes,
prunes weak ones, and rewires the topology over time.

Inspired by GPTSwarm ("Language Agents as Optimizable Graphs", ICML 2024),
AgentPrune, and G-Designer — reduced to a minimal, dependency-free core.

If you have prompts rather than a graph, start at `graphagents.prompts`:
`PromptRouter` makes the unit a prompt and keeps the graph underneath.
"""

from .agent import Agent, Message, Task
from .backends import Backend, MockBackend
from .graph import AgentGraph
from .runtime import GraphRuntime, RunTrace
from .improvement import SelfImprovementLoop
from .memory import ExperienceStore
from .evolution import AgentEvolver
from .persistence import save_state, load_state, graph_state, apply_state
from .rewards import cost_penalized, length_penalized
from .features import task_features, hash_features
from .contextual import LinUCBModel
from .composite import SubgraphAgent
from .harness import (
    Budget,
    HarnessEvent,
    Tool,
    ToolCallingBackend,
    Usage,
    make_tool,
    trim_history,
)
from .prompts import (
    MissingVariables,
    PromptRouter,
    PromptSet,
    PromptVariant,
    RunResult,
    VariantStats,
)
from .adapters import (
    CallableAdapter,
    FileAdapter,
    HTTPAdapter,
    PromptStudioAdapter,
    StudioSync,
    prompt_set_from_records,
)
from .offpolicy import (
    DecisionLog,
    doubly_robust,
    effective_sample_size,
    ips,
    snips,
    softmax_policy,
)
from .stats import bootstrap_mean, paired_difference, Interval
from .tournament import Tournament, TournamentResult
from .viz import render_html

__all__ = [
    "Agent",
    "Message",
    "Task",
    "Backend",
    "MockBackend",
    "AgentGraph",
    "GraphRuntime",
    "RunTrace",
    "SelfImprovementLoop",
    "ExperienceStore",
    "AgentEvolver",
    "save_state",
    "load_state",
    "graph_state",
    "apply_state",
    "cost_penalized",
    "length_penalized",
    "task_features",
    "hash_features",
    "LinUCBModel",
    "SubgraphAgent",
    "ToolCallingBackend",
    "Tool",
    "make_tool",
    "Budget",
    "Usage",
    "HarnessEvent",
    "trim_history",
    "PromptSet",
    "PromptVariant",
    "PromptRouter",
    "RunResult",
    "VariantStats",
    "MissingVariables",
    "PromptStudioAdapter",
    "FileAdapter",
    "HTTPAdapter",
    "CallableAdapter",
    "StudioSync",
    "prompt_set_from_records",
    "PromptService",
    "ServiceError",
    "serve",
    "DecisionLog",
    "ips",
    "snips",
    "doubly_robust",
    "softmax_policy",
    "effective_sample_size",
    "bootstrap_mean",
    "paired_difference",
    "Interval",
    "Tournament",
    "TournamentResult",
    "render_html",
]


# `graphagents.service` is imported lazily so that `python -m
# graphagents.service` does not execute the module twice (once via the
# package import, once via runpy), and so importing the library does not
# drag in http.server for callers who only want the graph.
_LAZY = {"PromptService": "service", "ServiceError": "service", "serve": "service"}


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)


__version__ = "0.6.0"
