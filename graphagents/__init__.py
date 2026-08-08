"""graphagents — a bare-bones agent framework with a graph intelligence layer.

Agents are nodes in a weighted directed graph. Tasks flow along edges,
routing decisions use graph algorithms (PageRank-weighted softmax routing),
and a self-improvement loop reinforces edges that produce good outcomes,
prunes weak ones, and rewires the topology over time.

Inspired by GPTSwarm ("Language Agents as Optimizable Graphs", ICML 2024),
AgentPrune, and G-Designer — reduced to a minimal, dependency-free core.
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
    "Tournament",
    "TournamentResult",
    "render_html",
]

__version__ = "0.3.0"
