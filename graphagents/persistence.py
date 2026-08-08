"""Persist learned graph state so training survives across processes.

Saves agent metadata and the full learned edge state (global weights,
per-task-type weights, visit counts). MockBackend skills are persisted too,
so evolved skills carry over. Loading applies state onto an existing graph:
build the graph in code as usual, then `load_state` to warm-start it.
"""

from __future__ import annotations

import json
from pathlib import Path

from .backends import MockBackend
from .graph import AgentGraph, EdgeStats


STATE_VERSION = 1


def graph_state(graph: AgentGraph) -> dict:
    """Snapshot the graph's learnable state as a JSON-safe dict."""
    agents = []
    for agent in graph.agents.values():
        entry: dict = {
            "name": agent.name,
            "role": agent.role,
            "is_entry": agent.is_entry,
            "is_terminal": agent.is_terminal,
        }
        if isinstance(agent.backend, MockBackend):
            entry["mock_skills"] = dict(agent.backend.skills)
            entry["mock_default_skill"] = agent.backend.default_skill
        agents.append(entry)

    edges = []
    for (src, dst), stats in graph.edges.items():
        entry = {
            "src": src,
            "dst": dst,
            "weight": stats.weight,
            "by_type": dict(stats.by_type),
            "visits": stats.visits,
            "total_reward": stats.total_reward,
            "posterior": {k: list(v) for k, v in stats.posterior.items()},
        }
        if stats.model is not None:
            entry["model"] = stats.model.to_dict()
        edges.append(entry)
    return {"version": STATE_VERSION, "agents": agents, "edges": edges}


def apply_state(graph: AgentGraph, state: dict) -> int:
    """Apply a saved state onto an existing graph.

    Edges between agents present in the graph are created/overwritten with
    the saved weights; saved agents missing from the graph are skipped.
    Returns the number of edges applied.
    """
    if state.get("version") != STATE_VERSION:
        raise ValueError(f"unsupported state version: {state.get('version')!r}")

    for entry in state.get("agents", []):
        agent = graph.agents.get(entry["name"])
        if agent is None:
            continue
        if "mock_skills" in entry and isinstance(agent.backend, MockBackend):
            agent.backend.skills = dict(entry["mock_skills"])
            agent.backend.default_skill = entry["mock_default_skill"]

    applied = 0
    for edge in state.get("edges", []):
        src, dst = edge["src"], edge["dst"]
        if src not in graph.agents or dst not in graph.agents:
            continue
        stats = EdgeStats(
            weight=edge["weight"],
            by_type=dict(edge["by_type"]),
            visits=edge["visits"],
            total_reward=edge["total_reward"],
            posterior={k: list(v) for k, v in edge.get("posterior", {}).items()},
        )
        if "model" in edge:
            from .contextual import LinUCBModel

            stats.model = LinUCBModel.from_dict(edge["model"])
        graph.edges[(src, dst)] = stats
        applied += 1
    return applied


def save_state(graph: AgentGraph, path: str | Path) -> None:
    Path(path).write_text(json.dumps(graph_state(graph), indent=2, sort_keys=True))


def load_state(graph: AgentGraph, path: str | Path) -> int:
    return apply_state(graph, json.loads(Path(path).read_text()))
