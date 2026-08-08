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
| Backends | `graphagents/backends.py` | `MockBackend` (deterministic, no API key; supports mutate/revert/clone) and `AnthropicBackend` (real Claude calls) |
| Graph | `graphagents/graph.py` | Weighted directed graph; per-task-type learnable edge weights; analytics |
| Algorithms | `graphagents/algorithms.py` | PageRank, label-propagation communities, Brandes betweenness, softmax — from scratch |
| Runtime | `graphagents/runtime.py` | Softmax routing with PageRank bias; **parallel fan-out** frontiers; **memory replay** |
| Memory | `graphagents/memory.py` | `ExperienceStore` — records every run, serves best-known paths for replay |
| Improvement | `graphagents/improvement.py` | The self-improvement loop (below), with EMA and **advantage** (REINFORCE-with-baseline) modes |
| Evolution | `graphagents/evolution.py` | Node-level optimization: mutate-and-select on agents, clone bottleneck agents |
| Persistence | `graphagents/persistence.py` | Save/load learned graph state as JSON — training survives across processes |
| Viz | `graphagents/viz.py` | Self-contained HTML report: network view, training curve, analytics table |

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

### Execution modes

- **Chain** (default): one agent per hop, sampled from the softmax.
- **Fan-out** (`GraphRuntime(fanout=k)`): a frontier of up to *k* agents works
  the task per hop, contributions merge in the shared message history, and the
  frontier converges when any branch reaches a terminal agent — breadth-limited
  DAG execution, GPTSwarm-style.
- **Replay** (`replay_probability > 0` + an `ExperienceStore`): occasionally
  skip exploration entirely and re-run the best path memory has for this task type.

## Quickstart

No dependencies, no API key:

```bash
python -m examples.demo          # watch the graph learn who's good at what
python -m examples.benchmark     # compare routing policies head-to-head
python -m unittest discover -s tests   # 21 tests, all stdlib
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
mean reward: 0.399 (epoch 0)  ->  0.896 (epoch 14)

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

`python -m examples.benchmark` runs the same world and task stream under four
routing policies (identical seeds):

```
policy     epoch-0    final   best  routes  edges
------------------------------------------------
random       0.396    0.507   0.96    33%     16
static       0.396    0.452   0.97    33%     16
ema          0.399    0.605   0.97   100%     21
full         0.392    0.894   0.97   100%     19

static    -11% vs random routing
ema       +19% vs random routing
full      +77% vs random routing
```

`routes` = fraction of task types whose learned greedy route includes the true
specialist. The full v0.2 stack (advantage learning + annealing + memory replay
+ evolution) nearly doubles the reward of random routing and finds the right
specialist for every task type; edge-learning alone (`ema`) finds the routes but
keeps exploring too long.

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

## Roadmap ideas

- ~~REINFORCE-style edge optimization with a baseline~~ ✅ v0.2 (`mode="advantage"`)
- ~~Parallel fan-out along multiple high-weight edges + result merging~~ ✅ v0.2 (`fanout=k`)
- ~~Persist learned graphs to disk and warm-start new task streams~~ ✅ v0.2 (`save_state`/`load_state`)
- ~~Auto-clone dominant/bottleneck agents~~ ✅ v0.2 (`AgentEvolver`)
- ~~Node-level optimization (evolve the agents, not just edges)~~ ✅ v0.2 (mutate-and-select)
- LLM-driven prompt evolution (rewrite underperformers' system prompts with a critic)
- True async/parallel execution of fan-out frontiers (threads or asyncio)
- Multi-graph tournaments: evolve populations of topologies, keep the winner
- Query-adaptive topologies (G-Designer proper): condition routing on task embeddings
