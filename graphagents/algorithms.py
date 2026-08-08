"""Graph intelligence algorithms, implemented from scratch (no dependencies).

These are the classic network-analysis tools, applied to the agent graph:

- pagerank: which agents are structurally important (used to bias routing)
- label_propagation: which agents cluster into "teams" (community detection)
- betweenness_centrality: which agents are bottlenecks (Brandes' algorithm)
- softmax: turn edge weights into a routing probability distribution
"""

from __future__ import annotations

import math
import random
from collections import deque


def pagerank(
    nodes: list[str],
    edges: dict[tuple[str, str], float],
    damping: float = 0.85,
    iterations: int = 50,
    tol: float = 1e-8,
) -> dict[str, float]:
    """Weighted PageRank over a directed graph.

    `edges` maps (src, dst) -> weight. Returns node -> score summing to 1.
    """
    if not nodes:
        return {}
    n = len(nodes)
    rank = {node: 1.0 / n for node in nodes}
    out_weight: dict[str, float] = {node: 0.0 for node in nodes}
    for (src, _dst), w in edges.items():
        out_weight[src] = out_weight.get(src, 0.0) + w

    for _ in range(iterations):
        new_rank = {node: (1.0 - damping) / n for node in nodes}
        # Dangling nodes redistribute their rank uniformly.
        dangling = sum(rank[node] for node in nodes if out_weight[node] == 0.0)
        for node in new_rank:
            new_rank[node] += damping * dangling / n
        for (src, dst), w in edges.items():
            if out_weight[src] > 0:
                new_rank[dst] += damping * rank[src] * (w / out_weight[src])
        delta = sum(abs(new_rank[node] - rank[node]) for node in nodes)
        rank = new_rank
        if delta < tol:
            break
    return rank


def label_propagation(
    nodes: list[str],
    edges: dict[tuple[str, str], float],
    iterations: int = 20,
    seed: int = 7,
) -> dict[str, int]:
    """Community detection via label propagation on the undirected projection.

    Returns node -> community id (ids are arbitrary but consistent).
    """
    rng = random.Random(seed)
    # Undirected weighted neighbors.
    neighbors: dict[str, dict[str, float]] = {node: {} for node in nodes}
    for (src, dst), w in edges.items():
        if src == dst:
            continue
        neighbors[src][dst] = neighbors[src].get(dst, 0.0) + w
        neighbors[dst][src] = neighbors[dst].get(src, 0.0) + w

    labels = {node: i for i, node in enumerate(nodes)}
    order = list(nodes)
    for _ in range(iterations):
        rng.shuffle(order)
        changed = False
        for node in order:
            if not neighbors[node]:
                continue
            # Pick the label with the highest total incident weight.
            weight_by_label: dict[int, float] = {}
            for other, w in neighbors[node].items():
                weight_by_label[labels[other]] = weight_by_label.get(labels[other], 0.0) + w
            best = max(weight_by_label.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            if best != labels[node]:
                labels[node] = best
                changed = True
        if not changed:
            break
    # Renumber communities 0..k-1 for stable output.
    remap: dict[int, int] = {}
    return {node: remap.setdefault(label, len(remap)) for node, label in labels.items()}


def betweenness_centrality(
    nodes: list[str],
    edges: dict[tuple[str, str], float],
) -> dict[str, float]:
    """Brandes' betweenness centrality on the unweighted directed graph.

    High betweenness = the agent sits on many shortest paths = a routing
    bottleneck worth watching (or duplicating).
    """
    adjacency: dict[str, list[str]] = {node: [] for node in nodes}
    for (src, dst) in edges:
        if src != dst:
            adjacency[src].append(dst)

    centrality = {node: 0.0 for node in nodes}
    for source in nodes:
        # BFS single-source shortest paths.
        stack: list[str] = []
        preds: dict[str, list[str]] = {node: [] for node in nodes}
        sigma = {node: 0.0 for node in nodes}
        sigma[source] = 1.0
        dist = {node: -1 for node in nodes}
        dist[source] = 0
        queue = deque([source])
        while queue:
            v = queue.popleft()
            stack.append(v)
            for w in adjacency[v]:
                if dist[w] < 0:
                    dist[w] = dist[v] + 1
                    queue.append(w)
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    preds[w].append(v)
        # Accumulate dependencies.
        delta = {node: 0.0 for node in nodes}
        while stack:
            w = stack.pop()
            for v in preds[w]:
                delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != source:
                centrality[w] += delta[w]
    return centrality


def softmax(scores: list[float], temperature: float = 1.0) -> list[float]:
    """Numerically stable softmax used for probabilistic routing."""
    if not scores:
        return []
    t = max(temperature, 1e-6)
    peak = max(scores)
    exps = [math.exp((s - peak) / t) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]
