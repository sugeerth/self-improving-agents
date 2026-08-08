# Self-Improving Graph Agents

A bare-bones agent framework with a **graph intelligence layer** on top: agents are
nodes in a weighted directed graph, tasks flow along edges, routing decisions use
classic network algorithms, and a self-improvement loop rewires the topology based
on outcomes. Zero dependencies for the core — the whole thing is stdlib Python.

```
                    ┌──────────────┐
                    │  dispatcher   │  (entry)
                    └──┬───┬───┬───┘
          learned ▲    │   │   │    ▲ pruned
          weights │    ▼   ▼   ▼    │ edges
             ┌────────┐ ┌──────┐ ┌─────────────┐
             │ senior │ │resear│ │ data_analyst │   ... agents as nodes
             │ coder  │ │ cher │ │              │
             └───┬────┘ └──┬───┘ └──────┬──────┘
                 ▼         ▼            ▼
              ┌─────────────────────────────┐
              │   reviewer  →  publisher    │  (terminal)
              └─────────────────────────────┘
```

## Why a graph layer?

Most popular agent frameworks — [LangChain/LangGraph](https://www.langchain.com/resources/ai-agent-frameworks) (~123k ⭐),
[MetaGPT](https://github.com/vivy-yi/awesome-agent-orchestration) (~62k ⭐), AutoGen (~53k ⭐), CrewAI (~42k ⭐) — let *you* wire
the agent topology by hand (a state machine, a crew, a conversation pattern). The graph
is static; the human is the topology engineer.

The research line this repo draws on treats the topology itself as the thing to learn:

- **[GPTSwarm: Language Agents as Optimizable Graphs](https://proceedings.mlr.press/v235/zhuge24a.html)** (ICML 2024) —
  agents as computational graphs; edge connectivity optimized with REINFORCE.
- **AgentPrune** — prune low-value communication edges to cut token cost.
- **[G-Designer](https://arxiv.org/pdf/2502.11127)**-style work — learn query-adaptive communication topologies.

`graphagents` distills that idea into a minimal, readable core: **the graph is the
policy**. Edge weights are the learned parameters; pruning and rewiring are the
structural search; PageRank/centrality/community detection are the observability layer.

## How it works

| Layer | Module | What it does |
|---|---|---|
| Agents | `graphagents/agent.py` | `Agent` = name + role + system prompt + pluggable backend |
| Backends | `graphagents/backends.py` | `MockBackend` (deterministic, no API key; mutate/revert/clone, per-call cost) and `AnthropicBackend` (real Claude calls) |
| Graph | `graphagents/graph.py` | Weighted directed graph; per-task-type learnable edge weights; analytics |
| Algorithms | `graphagents/algorithms.py` | PageRank, label-propagation communities, Brandes betweenness, softmax — from scratch |
| Runtime | `graphagents/runtime.py` | Two routers (**softmax** and **UCB1 optimism**); **parallel fan-out** frontiers (real threads); **memory replay**; cost accounting |
| Memory | `graphagents/memory.py` | `ExperienceStore` — records every run, serves best-known paths for replay |
| Improvement | `graphagents/improvement.py` | The self-improvement loop (below): EMA and **advantage** (REINFORCE-with-baseline) modes, pruning, rewiring, **plasticity** |
| Evolution | `graphagents/evolution.py` | Node-level optimization: mutate-and-select on agents, clone bottleneck agents |
| Rewards | `graphagents/rewards.py` | Reward shaping: **cost-penalized** (quality per dollar) and length-penalized objectives |
| Tournament | `graphagents/tournament.py` | **PBT-lite meta-optimization**: a population of graphs; losers inherit winners' learned state with perturbed hyperparameters |
| Persistence | `graphagents/persistence.py` | Save/load learned graph state as JSON — training survives across processes |
| Viz | `graphagents/viz.py` | Self-contained HTML report: network view, training + edge-weight-evolution charts, learned routes, analytics |

### The self-improvement loop

After each run, an evaluator scores the final output in `[0, 1]`, and:

1. **Reinforce** — every edge on the run's path is updated, per task type and
   globally. Two modes: `"ema"` (`w ← w + lr·(reward − w)`) and `"advantage"` —
   REINFORCE-with-baseline style, where a per-task-type running baseline turns
   rewards into advantages so better-than-average runs strengthen their edges
   even late in training (the closest stdlib analog of GPTSwarm's REINFORCE
   edge optimization).
2. **Prune** — edges visited often but consistently low-reward are removed
   (AgentPrune-style sparsification), never disconnecting an agent's last exit.
3. **Rewire** — occasionally add an exploratory edge between unconnected agents,
   so routes that don't exist yet can be discovered.
4. **Anneal** — routing temperature decays across epochs: explore early, exploit late.
5. **Remember** — every trace lands in the `ExperienceStore`; the runtime
   replays the best known path for a task type with some probability.
6. **Evolve** — the `AgentEvolver` mutates the worst-performing agent's backend
   (kept only if its attributed reward improves, else reverted) and clones an
   agent when its PageRank shows the whole graph routing through it.

### Routing strategies

- **softmax** (default): sample the next agent from a softmax over
  `edge_weight(type) × (1 + PageRank bias)`. Temperature controls exploration;
  anneal it during training.
- **ucb** (`GraphRuntime(strategy="ucb")`): UCB1-style optimism —
  `score = weight + bias + c·√(ln N / n)`. Exploration is a standing property
  of the router, not a schedule: edges that stop being visited regain their
  optimism bonus, which is exactly what makes the graph **self-healing under
  drift** (see below).

### Execution modes

- **Chain** (default): one agent per hop.
- **Fan-out** (`GraphRuntime(fanout=k)`): a frontier of up to *k* agents works
  the task per hop with snapshot semantics (frontier agents don't see each
  other's output), converging when any branch reaches a terminal —
  breadth-limited DAG execution, GPTSwarm-style. With `parallel=True` the
  frontier runs in real threads: a genuine wall-clock win for network-bound
  LLM backends.
- **Replay** (`replay_probability > 0` + an `ExperienceStore`): occasionally
  skip exploration entirely and re-run the best path memory has for this task type.

### Cost-aware optimization

Backends declare `cost_per_call`; every trace accumulates its total cost, and
`cost_penalized(evaluator, weight)` makes the objective *quality per cost* —
the AgentPrune motivation made explicit. Given two equally skilled agents at
different prices, the graph learns to route to the cheap one (tested).

### Self-healing under drift (`python -m examples.drift`)

At epoch 15 the senior coder's skill collapses and the junior's spikes. Does
the learned policy notice?

```
router                 pre-drift    dip  recovered  final
softmax (annealed)         0.920  0.509      never  0.761
softmax (warm)             0.895  0.277      never  0.411
ucb                        0.910  0.719   2 epochs  0.901
```

Softmax routing never recovers — once annealed onto a route it has no reason
to re-try edges it wrote off. UCB recovers in **two epochs** and re-routes to
the newly-good agent. There is also a `plasticity` option (weights decay
toward neutral, visit counts shrink) for worlds that drift continuously.

### Meta-optimization: tournaments (`python -m examples.tournament_demo`)

The improvement loop has hyperparameters of its own. `Tournament` runs
population-based training over them: candidates train in parallel worlds,
and each generation the bottom half is replaced by copies of the top half —
inheriting the winner's **learned graph state** (exploit) with **perturbed
hyperparameters** (explore). The improvement loop optimizes the graph; the
tournament optimizes the improvement loop.

## Quickstart

No dependencies, no API key:

```bash
python -m examples.demo             # watch the graph learn who's good at what
python -m examples.benchmark        # 5 policies x 8 seeds, mean ± std
python -m examples.drift            # self-healing when the world changes
python -m examples.tournament_demo  # PBT over the loop's hyperparameters
python -m unittest discover -s tests   # 34 tests, all stdlib
```

The demo also writes `learned_graph.json` (warm-startable via
`graphagents.load_state`) and `graph_report.html` — an offline, self-contained
visualization of the learned network, training curve, and analytics.

Real Claude-backed agents (optional):

```bash
pip install anthropic
export ANTHROPIC_API_KEY=...
python -m examples.claude_demo
```

### What the demo shows

Eight simulated agents with hidden skills (a strong coder, a weak coder, a strong
researcher, an intern, an analyst…), uniform edge weights at the start. Over 15
epochs of mixed code/research/analysis tasks:

```
mean reward: 0.694 (epoch 0)  ->  0.896 (epoch 14)

learned routes (greedy):
  code      dispatcher -> senior_coder -> publisher
  research  dispatcher -> researcher -> publisher
  analysis  dispatcher -> data_analyst -> publisher
```

The graph discovers, from rewards alone, that code tasks should route to the senior
coder and research to the researcher — no human wired that in. The analytics report
(PageRank, betweenness bottlenecks, community structure) prints before and after so
you can watch importance shift.

### Benchmark: does the graph intelligence pay for itself?

`python -m examples.benchmark` runs the same world and task stream under five
routing policies, across **8 seeds** (mean ± std, not one lucky rollout):

```
policy         final reward   routes
--------------------------------------
random         0.469 ± 0.029     33%
static         0.473 ± 0.025     33%
ema            0.643 ± 0.049    100%
full           0.872 ± 0.037    100%
full-ucb       0.860 ± 0.054    100%

static     +1% vs random routing
ema        +37% vs random routing
full       +86% vs random routing
full-ucb   +83% vs random routing
```

`routes` = fraction of task types whose learned greedy route includes the true
specialist. The full stack (advantage learning + annealing + memory replay +
evolution) nearly doubles random routing's reward and finds the right
specialist in every seed. `full-ucb` matches it in stationary worlds and is
the one that also survives drift (see below) — pick softmax+anneal for fixed
worlds, UCB for changing ones.

## Using it as a library

```python
from graphagents import Agent, AgentGraph, GraphRuntime, SelfImprovementLoop, Task

graph = AgentGraph()
graph.add_agent(Agent("router", "dispatcher", is_entry=True))
graph.add_agent(Agent("worker", "specialist"))
graph.add_agent(Agent("finisher", "synthesizer", is_terminal=True))
graph.add_edge("router", "worker")
graph.add_edge("worker", "finisher")

runtime = GraphRuntime(graph)
trace = runtime.run(Task("do the thing", task_type="code"))
print(trace.path, trace.final_output)

loop = SelfImprovementLoop(runtime, evaluator=my_scoring_fn)
loop.train([Task("...", "code")] * 8, epochs=10, anneal_to=0.06)
```

Any object with a `complete(system_prompt, task, history) -> str` method is a valid
backend, so plugging in another LLM provider (or a tool-using agent) is one class.

## Roadmap

- ~~REINFORCE-style edge optimization with a baseline~~ ✅ v0.2 (`mode="advantage"`)
- ~~Parallel fan-out along multiple high-weight edges + result merging~~ ✅ v0.2 (`fanout=k`)
- ~~Persist learned graphs to disk and warm-start new task streams~~ ✅ v0.2 (`save_state`/`load_state`)
- ~~Auto-clone dominant/bottleneck agents~~ ✅ v0.2 (`AgentEvolver`)
- ~~Node-level optimization (evolve the agents, not just edges)~~ ✅ v0.2 (mutate-and-select)
- ~~Principled exploration without temperature schedules~~ ✅ v0.3 (UCB1 routing)
- ~~True concurrent execution of fan-out frontiers~~ ✅ v0.3 (`parallel=True`, threads)
- ~~Self-healing under non-stationary worlds~~ ✅ v0.3 (UCB + plasticity, `examples/drift.py`)
- ~~Cost-aware routing (quality per dollar)~~ ✅ v0.3 (`cost_penalized`)
- ~~Population tournaments over graphs~~ ✅ v0.3 (`Tournament`, PBT-lite with state inheritance)
- ~~Multi-seed statistical benchmark + CI~~ ✅ v0.3
- LLM-driven prompt evolution (rewrite underperformers' system prompts with a critic)
- Query-adaptive topologies (G-Designer proper): condition routing on task embeddings
- Thompson-sampling router (posterior over edge quality instead of UCB bonus)
- Hierarchical graphs: a subgraph as a single node (teams of teams)
