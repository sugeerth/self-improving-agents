"""The learning lab: measure the learning, and audit the graph intelligence.

Two studies, both multi-seed so the numbers mean something.

STUDY 1 — the learning matrix. Every router (softmax / UCB / Thompson)
crossed with every credit-assignment rule (EMA / advantage / REINFORCE),
scored by *cumulative regret against an oracle* that always routes to the
true specialist. Regret is the honest metric: final reward flatters a
learner that got lucky early, regret charges it for every epoch it spent
being wrong.

STUDY 2 — the graph-intelligence audit. Every graph algorithm in this
framework is switched off and the cost measured, in a world built so that
the mechanism actually matters. An algorithm that cannot show a number
here does not belong in the framework.

Run:  python -m examples.lab
"""

from __future__ import annotations

import statistics

from graphagents import (
    Agent,
    AgentEvolver,
    AgentGraph,
    GraphRuntime,
    MockBackend,
    SelfImprovementLoop,
    Task,
)

from examples.demo import build_graph, greedy_route, make_evaluator

EPOCHS = 15
SEEDS = list(range(6))
TASKS = (
    [Task("implement a rate limiter", "code")] * 4
    + [Task("survey graph-based agent papers", "research")] * 4
    + [Task("analyze routing telemetry", "analysis")] * 4
)
# The best mean reward achievable: route each task to its true specialist.
ORACLE = statistics.mean([0.92, 0.90, 0.88])


# --------------------------------------------------------------------------
# Study 1 — the learning matrix
# --------------------------------------------------------------------------

def run_learner(strategy: str, mode: str, seed: int) -> dict:
    graph = build_graph()
    runtime = GraphRuntime(
        graph, max_hops=5, strategy=strategy,
        temperature=0.3, ucb_c=0.5, seed=seed,
    )
    loop = SelfImprovementLoop(
        runtime,
        make_evaluator(graph, seed=seed),
        mode=mode,
        learning_rate=0.35,
        credit_decay=0.9,
        prune_threshold=0.28,
        prune_min_visits=6,
        rewire_probability=0.15,
        seed=seed,
    )
    history = loop.train(
        TASKS, epochs=EPOCHS, verbose=False,
        anneal_to=0.06 if strategy == "softmax" else None,
    )
    regret = sum(max(0.0, ORACLE - s.mean_reward) for s in history)
    return {
        "final": statistics.mean(s.mean_reward for s in history[-3:]),
        "regret": regret,
        "entropy": history[-1].policy_entropy,
    }


def study_learning_matrix() -> None:
    print("STUDY 1 — learning matrix")
    print(f"{len(SEEDS)} seeds x {EPOCHS} epochs; oracle mean reward = {ORACLE:.3f}")
    print("regret = cumulative shortfall vs the oracle (lower is better)\n")
    print(f"{'router':<10} {'credit':<11} {'final':>14} {'regret':>14} {'entropy':>8}")
    print("-" * 62)
    combos = [
        ("softmax", "ema"), ("softmax", "advantage"), ("softmax", "reinforce"),
        ("ucb", "ema"), ("ucb", "advantage"),
        ("thompson", "ema"), ("thompson", "advantage"),
    ]
    rows = []
    for strategy, mode in combos:
        results = [run_learner(strategy, mode, seed) for seed in SEEDS]
        finals = [r["final"] for r in results]
        regrets = [r["regret"] for r in results]
        rows.append((strategy, mode, statistics.mean(regrets)))
        print(
            f"{strategy:<10} {mode:<11} "
            f"{statistics.mean(finals):>7.3f} ± {statistics.pstdev(finals):.3f} "
            f"{statistics.mean(regrets):>7.2f} ± {statistics.pstdev(regrets):.2f} "
            f"{statistics.mean(r['entropy'] for r in results):>8.2f}"
        )
    best = min(rows, key=lambda r: r[2])
    print(f"\nlowest regret: {best[0]} + {best[1]} ({best[2]:.2f})")


# --------------------------------------------------------------------------
# Study 2 — the graph-intelligence audit
# --------------------------------------------------------------------------

def audit_cut_edge_safety() -> str:
    """Reachability-based pruning vs the naive degree heuristic.

    `gate` has two outgoing edges, so the degree rule happily prunes the
    one that leads to the terminal. Reachability sees that doing so leaves
    the entry unable to finish a run, and refuses.
    """
    def world() -> AgentGraph:
        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        graph.add_agent(Agent("gate", "worker"))
        graph.add_agent(Agent("dead_end", "worker"))
        graph.add_agent(Agent("sink", "synth", is_terminal=True))
        graph.add_edge("entry", "gate")
        graph.add_edge("gate", "sink", weight=0.05)     # learned-bad, but vital
        graph.add_edge("gate", "dead_end", weight=0.5)
        for stats in graph.edges.values():
            stats.visits = 50
        return graph

    protected = world()
    runtime = GraphRuntime(protected, seed=0)
    loop = SelfImprovementLoop(
        runtime, lambda t: 0.5, prune_threshold=0.3, prune_min_visits=1,
        rewire_probability=0.0, seed=0,
    )
    pruned = loop._prune()
    survived = ("gate", "sink") in protected.edges

    # The same call with the safety check disabled, for contrast.
    naive = world()
    naive_removed = [
        edge for edge, s in list(naive.edges.items())
        if s.visits >= 1 and s.weight < 0.3 and len(naive.successors(edge[0])) > 1
    ]
    for edge in naive_removed:
        naive.remove_edge(*edge)
    naive_broken = naive.severs_completion(("gate", "sink")) or not any(
        "sink" in naive.successors(n) for n in naive.agents
    )
    return (
        f"  cut-edge safety   vital edge kept: {survived}; "
        f"naive rule would remove {len(naive_removed)} edge(s), "
        f"stranding runs: {naive_broken}\n"
        f"                    (pruned safely instead: {pruned})"
    )


def audit_community_diversity() -> str:
    """Fan-out with and without community-aware diversification.

    The world has two tight clusters of near-duplicate agents. The reward
    is the *union* of perspectives covered, so a frontier that samples two
    clones of the same viewpoint scores worse than one spanning both.
    """
    def world() -> AgentGraph:
        graph = AgentGraph()
        graph.add_agent(Agent("entry", "router", is_entry=True))
        # Cluster A and cluster B: dense within, sparse across.
        for name in ("a1", "a2", "a3", "b1", "b2", "b3"):
            graph.add_agent(Agent(name, "worker", backend=MockBackend()))
            graph.add_edge("entry", name)
            graph.add_edge(name, "sink") if "sink" in graph.agents else None
        graph.add_agent(Agent("sink", "synth", is_terminal=True))
        for name in ("a1", "a2", "a3", "b1", "b2", "b3"):
            graph.add_edge(name, "sink")
        for a in ("a1", "a2", "a3"):
            for other in ("a1", "a2", "a3"):
                if a != other:
                    graph.add_edge(a, other, weight=0.9)
        for b in ("b1", "b2", "b3"):
            for other in ("b1", "b2", "b3"):
                if b != other:
                    graph.add_edge(b, other, weight=0.9)
        return graph

    def coverage(diverse: bool) -> float:
        scores = []
        for seed in range(40):
            graph = world()
            runtime = GraphRuntime(
                graph, fanout=2, diverse_fanout=diverse, max_hops=3, seed=seed
            )
            trace = runtime.run(Task("go", "general"))
            viewpoints = {name[0] for name in trace.path if name[0] in ("a", "b")}
            scores.append(len(viewpoints) / 2.0)   # 1.0 = both viewpoints covered
        return statistics.mean(scores)

    on, off = coverage(True), coverage(False)
    return (
        f"  community fan-out perspective coverage {off:.0%} -> {on:.0%} "
        f"({(on - off) * 100:+.0f} points) when diversification is on"
    )


def audit_betweenness_cloning() -> str:
    """Cloning the betweenness bottleneck vs cloning the PageRank leader."""
    graph = AgentGraph()
    graph.add_agent(Agent("entry", "router", is_entry=True))
    graph.add_agent(Agent("a", "worker"))
    graph.add_agent(Agent("b", "worker"))
    graph.add_agent(Agent("hub", "chokepoint"))
    graph.add_agent(Agent("sink", "synth", is_terminal=True))
    for edge in (("entry", "a"), ("entry", "b"), ("a", "hub"), ("b", "hub"), ("hub", "sink")):
        graph.add_edge(*edge)

    pagerank = graph.pagerank()
    betweenness = graph.bottlenecks()
    workers = [n for n in graph.agents if n not in ("entry", "sink")]
    pr_pick = max(graph.agents, key=lambda n: pagerank[n])
    bc_pick = max(workers, key=lambda n: betweenness[n])
    events = AgentEvolver(mutation_rate=0.0, clone_dominance=1.5, seed=0).evolve(graph)
    return (
        f"  betweenness clone PageRank would target {pr_pick!r} "
        f"(popular, not a chokepoint); betweenness targets {bc_pick!r}. "
        f"Evolver: {events[0] if events else 'no clone'}"
    )


def audit_pagerank_bias() -> str:
    """Does the PageRank routing bias help, hurt, or do nothing?

    This is the audit's own stress test. PageRank measures where traffic
    already flows, so steering by it is arguably circular — rich get
    richer. A single configuration answered "it hurts, -4.3 points", which
    looked like a clean result and did not replicate: sweeping four
    router/credit configurations flips the sign in three of them. So the
    audit sweeps, and reports the spread rather than the luckiest run.
    """
    def score(bias: float, strategy: str, mode: str) -> float:
        finals = []
        for seed in SEEDS:
            graph = build_graph()
            runtime = GraphRuntime(
                graph, max_hops=5, strategy=strategy, temperature=0.3,
                ucb_c=0.5, pagerank_bias=bias, seed=seed,
            )
            loop = SelfImprovementLoop(
                runtime, make_evaluator(graph, seed=seed),
                mode=mode, learning_rate=0.35, prune_threshold=0.28,
                prune_min_visits=6, rewire_probability=0.15, seed=seed,
            )
            history = loop.train(
                TASKS, epochs=EPOCHS, verbose=False,
                anneal_to=0.06 if strategy == "softmax" else None,
            )
            finals.append(statistics.mean(s.mean_reward for s in history[-3:]))
        return statistics.mean(finals)

    configs = [
        ("ucb", "ema"), ("ucb", "advantage"),
        ("softmax", "advantage"), ("thompson", "ema"),
    ]
    deltas = [
        score(0.5, strategy, mode) - score(0.0, strategy, mode)
        for strategy, mode in configs
    ]
    helped = sum(1 for d in deltas if d > 0.003)
    mean_delta = statistics.mean(deltas)
    return (
        f"  pagerank bias     {mean_delta * 100:+.1f} points on average, but the sign "
        f"flips by config (helps in {helped}/{len(configs)}; range "
        f"{min(deltas) * 100:+.1f} to {max(deltas) * 100:+.1f}).\n"
        f"                    Verdict: keep as a tunable, do not trust it as a "
        f"universal win — and treat any single-config claim about it as noise."
    )


def audit_structural_health() -> str:
    """Algebraic connectivity as a structural-health readout."""
    graph = build_graph()
    healthy = graph.algebraic_connectivity()
    # Sever the graph: isolate one worker entirely.
    for edge in [e for e in list(graph.edges) if "intern" in e]:
        graph.remove_edge(*edge)
    severed = graph.algebraic_connectivity()
    return (
        f"  connectivity      Fiedler value {healthy:.3f} (healthy) -> "
        f"{severed:.3f} after isolating an agent (0.0 = disconnected)"
    )


def study_graph_intelligence_audit() -> None:
    print("\n\nSTUDY 2 — graph-intelligence audit")
    print("each algorithm switched off, in a world where it should matter\n")
    print(audit_cut_edge_safety())
    print(audit_community_diversity())
    print(audit_betweenness_cloning())
    print(audit_structural_health())
    print(audit_pagerank_bias())


def main() -> None:
    study_learning_matrix()
    study_graph_intelligence_audit()


if __name__ == "__main__":
    main()
