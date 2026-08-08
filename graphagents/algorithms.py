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


def _bfs_paths(
    source: str, adjacency: dict[str, list[str]], nodes: list[str]
) -> tuple[dict[str, int], dict[str, float]]:
    """Shortest-path distances and path counts from one source."""
    dist = {node: -1 for node in nodes}
    sigma = {node: 0.0 for node in nodes}
    dist[source] = 0
    sigma[source] = 1.0
    queue = deque([source])
    while queue:
        v = queue.popleft()
        for w in adjacency[v]:
            if dist[w] < 0:
                dist[w] = dist[v] + 1
                queue.append(w)
            if dist[w] == dist[v] + 1:
                sigma[w] += sigma[v]
    return dist, sigma


def betweenness_centrality(
    nodes: list[str],
    edges: dict[tuple[str, str], float],
    sources: list[str] | None = None,
    targets: list[str] | None = None,
) -> dict[str, float]:
    """Betweenness centrality on the unweighted directed graph.

    High betweenness = the agent sits on many shortest paths = a routing
    bottleneck.

    `sources` and `targets` restrict which paths count. This matters more
    than it sounds: all-pairs betweenness counts routes *no task ever
    takes*, so in an agent graph it happily crowns a peripheral agent that
    happens to sit between two other peripheral agents. Restricting to
    entry -> terminal measures flow along the routes tasks actually
    traverse, which is the only flow this system has.

    Uses the σ_s(v)·σ_v(t)/σ_s(t) decomposition (valid when
    d(s,v) + d(v,t) = d(s,t)), which handles source/target restriction
    directly.
    """
    adjacency: dict[str, list[str]] = {node: [] for node in nodes}
    for (src, dst) in edges:
        if src != dst and src in adjacency:
            adjacency[src].append(dst)

    sources = sources if sources is not None else nodes
    targets = targets if targets is not None else nodes
    centrality = {node: 0.0 for node in nodes}
    if not sources or not targets:
        return centrality

    # Single BFS per node; reused across every (source, target) pair.
    paths = {node: _bfs_paths(node, adjacency, nodes) for node in nodes}

    for source in sources:
        dist_s, sigma_s = paths[source]
        for target in targets:
            if source == target or dist_s[target] < 0:
                continue
            total = sigma_s[target]
            if total <= 0:
                continue
            for v in nodes:
                if v == source or v == target or dist_s[v] < 0:
                    continue
                dist_v, sigma_v = paths[v]
                if dist_v[target] < 0:
                    continue
                if dist_s[v] + dist_v[target] != dist_s[target]:
                    continue   # v is not on any shortest source->target path
                centrality[v] += sigma_s[v] * sigma_v[target] / total
    return centrality


def reachable_from(
    sources: list[str],
    edges: dict[tuple[str, str], float] | set[tuple[str, str]],
    skip: tuple[str, str] | None = None,
) -> set[str]:
    """Every node reachable from `sources`, optionally ignoring one edge.

    Used for cut-edge safety: a self-modifying topology must never prune
    an edge that severs entry agents from every terminal agent.
    """
    adjacency: dict[str, list[str]] = {}
    for edge in edges:
        if edge == skip:
            continue
        adjacency.setdefault(edge[0], []).append(edge[1])

    seen = set(sources)
    queue = deque(sources)
    while queue:
        node = queue.popleft()
        for neighbor in adjacency.get(node, ()):
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    return seen


def algebraic_connectivity(
    nodes: list[str],
    edges: dict[tuple[str, str], float],
    iterations: int = 400,
    tol: float = 1e-12,
) -> float:
    """Fiedler value: the second-smallest eigenvalue of the graph Laplacian.

    This is the spectral measure of how close a graph is to falling apart:
    it is exactly 0 for a disconnected graph and grows with redundancy of
    connection. For a topology that prunes and rewires *itself*, this is
    the honest structural-health number — a single scalar answering "how
    much damage can this graph still absorb?".

    Computed with power iteration on the shifted Laplacian M = cI - L,
    deflated against the known bottom eigenvector (the all-ones vector),
    so the dominant eigenvalue of the deflated operator is c - lambda_2.
    """
    n = len(nodes)
    if n < 2:
        return 0.0
    index = {name: i for i, name in enumerate(nodes)}

    # Undirected weighted projection.
    weights: list[dict[int, float]] = [{} for _ in range(n)]
    for (src, dst), w in edges.items():
        if src == dst:
            continue
        i, j = index[src], index[dst]
        weights[i][j] = weights[i].get(j, 0.0) + w
        weights[j][i] = weights[j].get(i, 0.0) + w
    degree = [sum(row.values()) for row in weights]
    if max(degree) <= 0:
        return 0.0
    shift = 2.0 * max(degree)

    # Deterministic start vector, projected orthogonal to the all-ones vector.
    vector = [math.sin(i + 1.0) for i in range(n)]

    def normalize(vec: list[float]) -> list[float]:
        mean = sum(vec) / n                      # deflate the ones-eigenvector
        vec = [v - mean for v in vec]
        norm = math.sqrt(sum(v * v for v in vec))
        if norm < 1e-15:
            return [0.0] * n
        return [v / norm for v in vec]

    vector = normalize(vector)
    eigenvalue = 0.0
    for _ in range(iterations):
        # M v = (shift - degree_i) v_i + sum_j w_ij v_j
        product = [
            (shift - degree[i]) * vector[i]
            + sum(w * vector[j] for j, w in weights[i].items())
            for i in range(n)
        ]
        product = normalize(product)
        if not any(product):
            return 0.0
        new_eigenvalue = sum(
            product[i]
            * (
                (shift - degree[i]) * product[i]
                + sum(w * product[j] for j, w in weights[i].items())
            )
            for i in range(n)
        )
        vector = product
        if abs(new_eigenvalue - eigenvalue) < tol:
            eigenvalue = new_eigenvalue
            break
        eigenvalue = new_eigenvalue
    return max(0.0, shift - eigenvalue)


def softmax(scores: list[float], temperature: float = 1.0) -> list[float]:
    """Numerically stable softmax used for probabilistic routing."""
    if not scores:
        return []
    t = max(temperature, 1e-6)
    peak = max(scores)
    exps = [math.exp((s - peak) / t) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]
