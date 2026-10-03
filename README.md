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

## Start here: the prompt API

Most people don't have a graph. They have **one prompt and three other versions
of it they are arguing about**. `graphagents.prompts` is that API — the unit is
a prompt, and the graph does the learning underneath:

```python
from graphagents import PromptRouter, PromptSet, PromptVariant

router = PromptRouter(PromptSet("summarize", [
    PromptVariant("terse",    "Summarize in one sentence: {text}"),
    PromptVariant("bullets",  "Summarize as bullet points: {text}"),
    PromptVariant("detailed", "Summarize with key points and context: {text}"),
]), execute=False)

decision = router.route({"text": article})   # picks a variant, renders it
...                                          # you run decision.prompt
router.feedback(decision.run_id, 0.9)        # tell it how that went
router.stats()                               # who's winning, with error bars
```

`execute=False` makes it a **decision service**: it names the variant and hands
you the rendered prompt, your platform executes it and owns the API key, and you
report the outcome. Pass a client and use `router.run(...)` if you'd rather it
execute too.

It is an A/B test that never has to end, and it differs from one in three ways
that matter (all measured in `python -m examples.prompt_studio`):

**1. Traffic follows the winner while the test runs.** Over 400 calls to four
variants, a fixed even split sends 300 calls to a worse prompt. This sent 61:

```
variant      uses            mean reward
bullets       339   0.808 [0.796, 0.820]
detailed       39   0.643 [0.601, 0.686]
terse          17   0.516 [0.473, 0.559]
headline        5   0.308 [0.244, 0.359]
```

**2. The winner can be conditional.** When one prompt wins on code questions and
another on prose, an A/B test reports "no significant difference" and picks one.
Contextual routing (LinUCB over the *input variables*) sends each call to the one
that wins on it, and beats **both** fixed choices — 600 calls, identical traffic
and identical noise draws:

```
policy                  mean reward
contextual router             0.888
always prose                  0.589
random                        0.580
always code                   0.567

Routing beats the best fixed prompt by +51%.
6/6 held-out inputs routed to the prompt that is actually better.
leader(): None
```

That last line is the point. `leader()` returns `None` because neither prompt
wins overall — an A/B test that named one would be reporting an artifact. It also
returns `None` while the top two confidence intervals overlap, and while *any*
variant is untried, because an untried prompt could be the best one.

**3. Editing a prompt doesn't corrupt the results.** Learned performance is keyed
to a fingerprint of what actually reaches the model — template, system prompt,
model, tools. Edit a prompt in your studio and that variant starts over; the
untouched ones keep their history:

```
someone edited a prompt; re-pulled:
  {'added': [], 'removed': [], 'edited': ['bullets'], 'kept': ['terse']}
    terse      uses=  11  mean=0.498
    bullets    uses=   0  mean=0.000
```

Its 289 observations were measured on text that no longer exists. Carrying them
forward would credit the new prompt with a result nobody ever observed — which
is the quiet way prompt dashboards start lying.

### Plugging into a prompt studio

"Prompt studio" is a category, not a product — PromptLayer, PromptHub, Portkey,
Bedrock Prompt Management, Langfuse, a Git repo of YAML. They agree on two
operations, which is the whole adapter contract:

```python
fetch(name)            -> PromptSet          # the prompt and its variants
publish(name, payload) -> None               # here is how they performed
```

Three adapters ship: `FileAdapter` (a directory of JSON — every studio can
export JSON, so this needs no integration at all), `HTTPAdapter` (a generic REST
endpoint, stdlib `urllib`), and `CallableAdapter` (wrap two functions if your
studio has an SDK). `prompt_set_from_records` maps a vendor's JSON by naming
their keys, so a new studio is usually a few keyword arguments rather than a new
class. `StudioSync` is the loop on top — pull, route, publish, and re-pull safely
after someone edits a prompt.

```python
from graphagents import FileAdapter, StudioSync

sync = StudioSync(FileAdapter("./prompts"), "summarize", state_path="./state.json")
result = sync.ensure().route({"text": article})
sync.ensure().feedback(result.run_id, 0.9)
sync.publish()          # learned stats land next to the prompts
sync.refresh()          # re-pull after an edit; reports added/removed/edited/kept
```

### Over HTTP

Your studio is probably not a Python process. `graphagents.service` puts the same
thing behind JSON, stdlib only:

```bash
python -m graphagents.service --prompt-set summarize.json --state-dir ./state
```

```
POST /v1/prompt_sets/summarize/route   {"variables": {"text": "..."}}
  -> {"run_id": "...", "variant_id": "bullets", "prompt": "Summarize as..."}

POST /v1/feedback   {"run_id": "...", "reward": 0.9}
  -> {"ok": true}
```

Two calls. Also `POST /v1/prompt_sets` (register), `/best` (recommendation for an
input), `GET .../stats`, `GET .../export`, `POST /v1/save`, `GET /healthz`, with
optional bearer-token auth. `PromptService` holds all the logic with no HTTP in
it, so you can mount it inside Flask/FastAPI/Lambda by calling the methods
directly — `serve()` is a thin `http.server` shim over the same object.

### The console

`GET /` serves an operator console for whatever the router has learned — no build
step, no dependencies, one HTML file.

![The prompt router console](docs/console.png)

The layout follows what the thing actually does. The **verdict** is the one lifted
element on the page, because refusing to call a winner is the whole argument: it
reads *"too early to call"* — with the overlapping intervals quoted — until the
evidence separates. The **policy graph** on the left is not an illustration; edge
thickness is the learned weight, so you are looking at the routing decision
itself. **Variants** are intervals rather than point estimates, and the **traffic
chart** shows the share moving during the run.

The console runs in two modes from the same file. Served by
`graphagents.service`, it polls the real router and its buttons make real
`route`/`feedback` calls — the burst button and the prompt editor stand down,
since a synthetic reward would be fabricated data and the prompts belong to your
studio. Opened standalone, it falls back to an in-page simulation of the same
UCB + EMA + bootstrap arithmetic, so you can click through the whole argument —
including editing a prompt and watching its history reset — with nothing running:

> **[Open the console](https://claude.ai/code/artifact/79f4c91a-7c63-4882-a764-5e30fa430957)** — live, no install.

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
| Backends | `graphagents/backends.py` | `MockBackend` (deterministic, no API key; mutate/revert/clone, per-call cost) and `AnthropicBackend` (single-shot Claude calls) |
| **Harness** | `graphagents/harness.py` | `ToolCallingBackend`: the real tool-use loop, failure containment, token/dollar accounting, budgets, context trimming, structured events |
| Testing | `graphagents/testing.py` | Scripted Messages-API transport — exercise the whole harness offline, no API key |
| Graph | `graphagents/graph.py` | Weighted directed graph; per-task-type learnable edge weights; analytics |
| Algorithms | `graphagents/algorithms.py` | PageRank, label-propagation communities, Brandes betweenness, **reachability/cut-edge detection**, **algebraic connectivity** (Laplacian power iteration), softmax — all from scratch |
| Runtime | `graphagents/runtime.py` | Four routers (**softmax**, **UCB1**, **Thompson sampling**, **contextual LinUCB**); **community-diversified parallel fan-out** (real threads); **memory replay**; cost accounting; decision recording |
| Features | `graphagents/features.py` | Hashed n-gram vectorizer — turns a task's *text* into features so routing needs no human label |
| Contextual | `graphagents/contextual.py` | LinUCB per-edge reward models; Sherman-Morrison updates, no matrix inversion on the hot path |
| Off-policy | `graphagents/offpolicy.py` | IPS / SNIPS / doubly-robust estimators + effective sample size — score a router without running it |
| Composite | `graphagents/composite.py` | `SubgraphAgent`: a whole graph usable as one agent (hierarchy) |
| Stats | `graphagents/stats.py` | Bootstrap CIs, paired-difference tests, effect sizes |
| Memory | `graphagents/memory.py` | `ExperienceStore` — records every run, serves best-known paths for replay |
| Improvement | `graphagents/improvement.py` | The self-improvement loop: **EMA / advantage / true REINFORCE** credit assignment, **credit decay**, **adaptive step sizes**, cut-edge-safe pruning, optimistic rewiring, plasticity, entropy diagnostics |
| Evolution | `graphagents/evolution.py` | Node-level optimization: mutate-and-select on agents, clone bottleneck agents |
| Rewards | `graphagents/rewards.py` | Reward shaping: **cost-penalized** (quality per dollar) and length-penalized objectives |
| Tournament | `graphagents/tournament.py` | **PBT-lite meta-optimization**: a population of graphs; losers inherit winners' learned state with perturbed hyperparameters |
| Persistence | `graphagents/persistence.py` | Save/load learned graph state as JSON — training survives across processes |
| Viz | `graphagents/viz.py` | Self-contained HTML report: network view, training + edge-weight-evolution charts, learned routes, analytics |

### The self-improvement loop

After each run, an evaluator scores the final output in `[0, 1]`, and:

1. **Assign credit** — every edge on the run's path is updated, per task type
   and globally, by one of three rules (`ema`, `advantage`, `reinforce`), with
   optional positional discounting and per-edge adaptive step sizes. Details
   under [Credit assignment](#credit-assignment).
2. **Prune** — edges visited often but consistently low-reward are removed
   (AgentPrune-style sparsification) — unless removing one would leave an entry
   agent unable to reach any terminal, checked by reachability rather than
   guessed from degree.
3. **Rewire** — add an exploratory edge between unconnected agents, either at
   random or (`rewire_strategy="optimistic"`) aimed at the agent with the best
   attributed reward, so structure search is guided rather than blind.
4. **Anneal** — softmax routing temperature decays across epochs: explore
   early, exploit late. UCB and Thompson carry their own exploration instead.
5. **Remember** — every trace lands in the `ExperienceStore`; the runtime
   replays the best known path for a task type with some probability.
6. **Evolve** — the `AgentEvolver` mutates the worst-performing agent's backend
   (kept only if its attributed reward improves, else reverted) and clones the
   agent with the highest *betweenness*, i.e. the real structural chokepoint.

## The execution harness

The routing layer decides *which* agent runs. The harness is what then has to
survive contact with a real model — and it is where a framework that demos
well usually stops working.

`ToolCallingBackend` runs the actual Messages API tool loop: the model asks
for a tool, the tool runs, the result goes back, and it repeats until there is
an answer. Parallel tool calls come back in a **single** user message (splitting
them across turns trains the model out of calling tools in parallel), and every
`tool_use` gets a matching `tool_result`.

```python
from graphagents import Agent, ToolCallingBackend, make_tool

calculator = make_tool(
    "calculate", "Evaluate an arithmetic expression.",
    lambda p: str(eval(p["expression"])),
    expression={"type": "string"},
)
agent = Agent("analyst", "numerical analyst")
agent.backend = ToolCallingBackend(tools=[calculator], model="claude-opus-5")
```

**Failure is just low reward.** A raising tool, an API outage, a refusal, or a
budget overrun never escapes `handle()` — it returns a `Message` flagged
`failed`. That one decision means the graph layer needs *no* failure-handling
code: a broken agent simply scores badly, and the learning loop routes around
it. In `examples/harness_demo.py`, with one agent's API hard-down:

```
60 runs; the broken agent was chosen 1 time(s), last at epoch 3
per-epoch selections of the broken agent: [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
learned weight -> healthy_agent: 1.00
learned weight -> broken_agent:  0.02
```

UCB probed the failing agent, was burned once, and never went back. Outage
handling falls out of ordinary learning rather than a separate retry policy.

The harness also covers the parts that bite in production:

| Concern | What it does |
|---|---|
| **Accounting** | Tokens and dollars from `response.usage` × a per-model price table — so `cost_penalized` optimizes real spend, not a hand-set constant. Cache reads bill at 0.1×, writes at 1.25× |
| **Budgets** | Hard ceilings on cost / tokens / tool calls, checked **before** each request — discovering an overrun afterwards means you already paid for it |
| **Context** | History trimmed to a character budget, keeping the framing and the recent state, so a long run doesn't grow its prompt until it 400s |
| **Stop reasons** | `tool_use`, `pause_turn` (resumed), `max_tokens` (flagged), and `refusal` — checked *before* reading `content`, which is empty on a refusal |
| **Observability** | Every request, tool call, result, and error emits a structured `HarnessEvent` |

Testing it needs no API key: the client is injected, and
`graphagents/testing.py` provides a transport with the real wire shape, so all
of the above is exercised end to end offline. `examples/harness_demo.py` runs
that way by default and takes `--live` to run the identical code path against
Claude.

> Scope note: the harness is verified against that scripted transport, not
> against the live API — this environment had no API key. The request shapes
> follow the Messages API and the SDK is a real dependency, but a live smoke
> test is still worth running before trusting it in production.

## The graph intelligence, and why each piece is there

Plenty of projects import a graph library, print a centrality table, and call
it graph intelligence. The test that matters is different: **if you switched
this algorithm off, would anything get worse?** Every algorithm below has a
job, and `python -m examples.lab` measures what happens when it is removed.

| Algorithm | Its job here | What the audit measures |
|---|---|---|
| **Reachability / cut edges** | Refuse to prune an edge that leaves an entry agent unable to reach *any* terminal | The naive "keep ≥1 outgoing edge" rule removes a vital edge and strands every run; the reachability check keeps it |
| **Label-propagation communities** | Diversify parallel fan-out — same community = densely interconnected = *substitutable*, so two of them is one opinion twice | Perspective coverage **80% → 100%** with diversification on |
| **Betweenness centrality**, restricted to entry→terminal flow | Pick which agent to clone: the structural chokepoint on routes tasks actually take | PageRank would clone `'sink'` — the terminal, popular but relieving nothing. Flow-restricted betweenness targets the hub every route crosses |
| **Algebraic connectivity** (Fiedler value, power iteration on the Laplacian) | One-number structural health for a topology that edits itself | 1.500 on a healthy graph → **0.000** the moment an agent is isolated |
| **PageRank** | Descriptive: importance in analytics and node sizing. Optionally biases routing | **Sign flips by configuration** — see below |

### The honest one

Routing bias from PageRank is the mechanism I most expected to justify, and
the audit refused to confirm it. One configuration produced a clean "it hurts,
−4.3 points"; sweeping four router/credit configurations flipped the sign in
three of them (**+1.1 points on average, range −4.3 to +5.9**). The reason is
structural: PageRank measures where traffic *already* flows, so steering by it
is partly circular — rich get richer. It stays in the framework as a tunable
and as an analytics readout, not as a claimed win. The single-config version of
that result is in the git history precisely because it looked convincing and
was noise.

### The one the audit caught

Betweenness shipped first in its textbook all-pairs form, and looking at an
actual trained run exposed the flaw: the graph was cloning `junior_coder` and
`intern` — **its two weakest agents**. All-pairs betweenness credits an agent
for sitting between two peripheral agents on a route no task ever runs, and in
an agent graph most node pairs are exactly that.

The fix is to measure flow where flow exists: betweenness restricted to
**entry → terminal** paths, the only routes a task can take. Two guards came
with it — an agent off the task route now scores 0.0, and a chokepoint whose
attributed reward is below median is not cloned, because widening the road to
nowhere is not an improvement. Both are regression-tested.

That is the standard the rest of the table is held to.

### Routing strategies

- **softmax** (default): sample the next agent from a softmax over
  `edge_weight(type) × (1 + PageRank bias)`. Temperature controls exploration;
  anneal it during training.
- **ucb** (`GraphRuntime(strategy="ucb")`): UCB1-style optimism —
  `score = weight + bias + c·√(ln N / n)`. Exploration is a standing property
  of the router, not a schedule: edges that stop being visited regain their
  optimism bonus, which is exactly what makes the graph **self-healing under
  drift** (see below).
- **thompson** (`strategy="thompson"`): Bayesian. Each edge carries a
  Beta(α, β) posterior over its success rate *per task type*, updated with
  fractional evidence (`α += r`, `β += 1−r`). Routing samples the posteriors
  and takes the argmax, so exploration falls out of genuine uncertainty and
  concentrates automatically as evidence accumulates — no tuning knob at all.

### Query-adaptive routing: the label goes away

Every router above keys on `task.task_type` — a discrete label a human
attaches. That is a hard ceiling: a task type the graph has never been given
cannot be routed, only guessed at.

`strategy="contextual"` removes the label from the loop. Each edge fits a
**LinUCB** model (Li et al. 2010) over the task's *text* features and routes by
`θ·x + α·√(xᵀA⁻¹x)` — predicted reward plus a confidence radius that shrinks
in directions the edge has evidence for. `A⁻¹` is maintained by
Sherman-Morrison rank-1 updates, so nothing is ever inverted on the hot path
(unit-tested against a brute-force Gauss-Jordan inverse).

The payoff is generalization, measured on task types held out of training
entirely (`python -m examples.generalization`, 10 seeds):

```
router              held-out reward     specialist chosen
ucb            0.440 [0.440, 0.440]                  33%   <- chance
thompson       0.493 [0.434, 0.553]                  42%
contextual     0.702 [0.667, 0.737]                  72%

contextual - ucb       0.262 [0.227, 0.297]  (significant, paired by seed)
contextual - thompson  0.209 [0.148, 0.268]  (significant, paired by seed)
```

33% is exactly chance among three specialists — which is the honest
description of what a task-type router can do with a label it has never seen.

This is bag-of-words similarity, not semantic understanding: a task worded
entirely unlike anything seen before will not generalize, and a test asserts
that boundary. Swap in real embeddings by passing any callable returning a
sparse feature dict.

### Off-policy evaluation: score a router you have not run

Changing routers costs real model calls. But the softmax router already
records the probability it assigned to every choice, and that propensity is
exactly what is needed to estimate a *different* policy's value from logs you
already have — **IPS**, **SNIPS**, and **doubly-robust** estimators, plus
effective sample size as the "should I trust this?" diagnostic.

`python -m examples.offpolicy_demo` validates the estimators rather than
trusting them: log under an exploratory policy, estimate a greedy one, then
actually run the greedy one and compare.

```
logging policy actual value   0.587 [0.571, 0.600]
target policy TRUE value      0.868 [0.833, 0.892]

estimator                estimate      mean abs error
IPS          0.829 [0.779, 0.875]             0.0460
SNIPS        0.823 [0.781, 0.848]             0.0457
DR           0.825 [0.788, 0.849]             0.0431

effective sample size 108 of 240 logged decisions
```

The estimators land within ~0.045 of the truth while the logs themselves
averaged 0.587 — they bridged the gap rather than echoing the data. Validity
needs **support**: a fully greedy logging policy teaches you nothing about
alternatives, which is a concrete argument for keeping exploration on in
production.

### Hierarchy: a graph as an agent

`SubgraphAgent` wraps an entire `AgentGraph` behind the ordinary
`handle(task, history)` interface, so a trained team drops into a parent graph
as a single node and the parent learns when to route to *the team* without
knowing its internals. A flat graph of 40 agents is close to unlearnable —
every edge needs its own evidence — while 6 teams of 6 keeps the number of
decisions tractable at each level, and each level learns from its own reward.

### Credit assignment

How a scalar reward becomes an update on the edges that earned it:

- **`ema`** — `w += lr·(reward − w)`. Converges to the mean reward through
  that edge.
- **`advantage`** — a per-task-type baseline turns rewards into advantages, so
  above-average runs still strengthen their edges late in training when every
  reward is high.
- **`reinforce`** — the real policy gradient. The softmax router records which
  edges were on offer and the probabilities it assigned; the update is the
  exact log-likelihood gradient in logit space, `(1[chosen] − p)`, so unchosen
  alternatives are actively pushed down in proportion to the probability the
  policy wasted on them. This is the GPTSwarm edge rule rather than a
  stand-in for it. Requires the stochastic softmax policy.

Two refinements apply to any mode: **`credit_decay`** (γ) discounts credit by
distance from the observed reward, and **`adaptive_lr`** gives each edge an
AdaGrad-style step (`lr/√(G+1)`) so well-evidenced edges settle while rare ones
stay plastic.

### Diagnostics

Every epoch reports **normalized policy entropy** (1.0 = uniform routing,
0.0 = fully deterministic), computed from the decisions actually taken — you
watch exploration collapse as the graph converges, instead of inferring it.
It is quantized for small option sets, so read it over a window, not per epoch.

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

### The learning matrix (`python -m examples.lab`)

Every router crossed with every credit rule, scored by **cumulative regret
against an oracle** that always routes to the true specialist. Regret is the
honest metric: final reward flatters a learner that got lucky early, regret
charges it for every epoch it spent wrong.

```
router     credit               final         regret  entropy
softmax    ema           0.877 ± 0.018    2.55 ± 0.46     0.22
softmax    advantage     0.833 ± 0.061    2.48 ± 0.82     0.31
softmax    reinforce     0.849 ± 0.038    3.63 ± 0.39     0.32
ucb        ema           0.862 ± 0.046    1.10 ± 0.12     0.24
ucb        advantage     0.825 ± 0.028    1.87 ± 0.28     0.37
thompson   ema           0.852 ± 0.030    2.39 ± 0.19     0.25
thompson   advantage     0.855 ± 0.023    2.19 ± 0.26     0.32
```

Two results worth stating plainly:

- **UCB + EMA wins on regret by more than 2×** (1.10 vs 2.19–3.63). Final
  reward alone would have called this a tie — softmax+EMA even edges it out at
  0.877. Regret exposes that UCB gets to the right routes *sooner* and stops
  paying for exploration it no longer needs.
- **REINFORCE has the worst regret (3.63)** despite being the most
  theoretically principled rule here. The exact policy gradient is
  high-variance: with 12 tasks per epoch it spends its early budget pushing
  probability around before it settles. It is the right tool with more data
  per update, and the wrong default at this scale. It ships because it is
  correct and instructive, not because it won.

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
python -m examples.lab              # learning matrix + graph-intelligence audit
python -m examples.generalization   # routing tasks nobody labelled
python -m examples.offpolicy_demo   # estimate a router you never ran
python -m examples.harness_demo     # tool use, failure containment, budgets
python -m examples.prompt_studio    # the prompt API, studio sync, HTTP service
python -m unittest discover -s tests   # 171 tests, all stdlib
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
- ~~Thompson-sampling router~~ ✅ v0.4 (`strategy="thompson"`)
- ~~Query-adaptive routing (G-Designer proper)~~ ✅ v0.5 (`strategy="contextual"`, LinUCB on task text)
- ~~Hierarchical graphs: a subgraph as a single node~~ ✅ v0.5 (`SubgraphAgent`)
- ~~Off-policy evaluation of routing policies~~ ✅ v0.5 (IPS/SNIPS/DR, validated)
- ~~A prompt-first API: the unit is a prompt, not a hand-built graph~~ ✅ v0.6 (`PromptRouter`)
- ~~Prompt-studio integration + an HTTP API~~ ✅ v0.6 (`adapters`, `service`)
- LLM-driven prompt evolution (rewrite underperformers' system prompts with a critic)
- Real embeddings behind the feature interface (the vectorizer is pluggable)
- Per-decision credit for off-policy evaluation beyond the first hop
