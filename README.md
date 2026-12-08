# self-improving-agents

[![ci](https://github.com/sugeerth/self-improving-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/sugeerth/self-improving-agents/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sugeerth/self-improving-agents/blob/main/examples/quickstart.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Agents that improve themselves against a score you can check.** Five projects with the same
loop at different levels: propose a change, measure it on held-out data, keep it only if the
number moved.

## See it in one minute

Open the notebook above on a free Colab CPU. No API key. It evolves two
extraction rules and prints the held-out score before and after:

```text
email     | baseline F1 0.714 -> final F1 1.000 (+0.286)
phone     | baseline F1 0.154 -> final F1 0.892 (+0.738)    # with --no-meta
```

Then it trains a graph of agents and prints the routes it learned:

```text
edges: 16 initial  ->  21 after prune/rewire

learned routes (greedy):
  code      dispatcher -> senior_coder -> publisher
  research  dispatcher -> researcher -> publisher
  analysis  dispatcher -> data_analyst -> publisher
```

## The loop they share

```mermaid
flowchart LR
    P[Propose a change] --> M[Measure on held-out data]
    M --> K{"Did the score improve?"}
    K -- yes --> A[Keep it]
    K -- no --> D[Discard it]
    A --> P
    D --> P
```

What changes between folders is the thing being improved: a regex, the routing between agents,
a RAG configuration, a training curriculum, or a training run. The rule is the same in each: the score that decides is
never the one the search was steered by.

## What's inside

| Folder | What improves itself | Measured by | Dependencies |
|---|---|---|---|
| [`graph-agents/`](graph-agents/) | The routing between agents: agents are nodes in a weighted graph, and outcomes rewire the edges | Benchmarks, drift recovery, off-policy evaluation against ground truth | Standard library only |
| [`rule-evolution/`](rule-evolution/) | Interpretable extraction rules (regexes), evolved by a team of agents | Held-out F1, never used to steer the search | Standard library only |
| [`rag-search/`](rag-search/) | The configuration of a retrieval-augmented agent: retrieval depth, hybrid weighting, prompt style, reflection | Faithfulness and accuracy on multi-hop QA, against latency | PyTorch, Transformers, LangGraph |
| [`evolve-rl/`](evolve-rl/) ([results page](https://sugeerth.github.io/self-improving-agents/)) | Which kind of problem a reasoning policy practises next, chosen by a bandit curriculum | Held-out trace accuracy over 60 runs, 4 curricula × 3 rewards | PyTorch |
| [`training-loop/`](training-loop/) | An LLM training run, driven by a Trainer, Evaluator, Judge and MetaJudge hierarchy with Hyperband scheduling | Training and evaluation metrics, on a live dashboard | PyTorch |

Each folder is self-contained: its own README, dependencies and tests. Nothing is imported
across folders.

## Run the tests

```bash
cd graph-agents   && python -m unittest discover -s tests -v
cd rule-evolution && pip install pytest && pytest -q
cd rag-search     && pip install pytest && pytest tests -q
cd training-loop  && pip install numpy pytest tiktoken torch && pytest tests/ -q
cd evolve-rl      && pip install torch && python -m unittest -v
```

CI (`.github/workflows/ci.yml`) runs all five, plus the `graph-agents` demos.

## Where this came from

Commit history from each original repo is preserved under its folder.

| Folder | Original repo |
|---|---|
| `graph-agents/` | `sugeerth/Self-improving-graph-agents-` |
| `rule-evolution/` | `sugeerth/rsi-agents` |
| `rag-search/` | `sugeerth/ares` |
| `training-loop/` | `sugeerth/self-learning-llm-training` |
| `evolve-rl/` | new in this repo |

Clone commands and links inside `rule-evolution/` and `training-loop/` still point at the
original public repos.

## License

MIT. See [LICENSE](LICENSE).
