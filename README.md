# self-improving-agents

**Agents that improve themselves against a score you can check.** Four projects with the same
loop at different levels: propose a change, measure it on held-out data, keep it only if the
number moved.

| Folder | What improves itself | Measured by | Dependencies |
|---|---|---|---|
| [`graph-agents/`](graph-agents/) | The routing between agents: agents are nodes in a weighted graph, and outcomes rewire the edges | Benchmarks, drift recovery, off-policy evaluation against ground truth | Standard library only |
| [`rule-evolution/`](rule-evolution/) | Interpretable extraction rules (regexes), evolved by a team of agents | Held-out F1, never used to steer the search | Standard library only |
| [`rag-search/`](rag-search/) | The configuration of a retrieval-augmented agent: retrieval depth, hybrid weighting, prompt style, reflection | Faithfulness and accuracy on multi-hop QA, against latency | PyTorch, Transformers, LangGraph |
| [`training-loop/`](training-loop/) | An LLM training run, driven by a Trainer, Evaluator, Judge and MetaJudge hierarchy with Hyperband scheduling | Training and evaluation metrics, on a live dashboard | PyTorch |

Each folder is self-contained: its own README, dependencies and tests. Nothing is imported
across folders.

## Try it in Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sugeerth/self-improving-agents/blob/main/examples/quickstart.ipynb)

[`examples/quickstart.ipynb`](examples/quickstart.ipynb) runs `rule-evolution` and the `graph-agents` demo on a free Colab CPU in under a minute. Standard library only, no API key.

## Run the tests

```bash
cd graph-agents   && python -m unittest discover -s tests -v
cd rule-evolution && pip install pytest && pytest -q
cd rag-search     && pip install pytest && pytest tests -q
cd training-loop  && pip install numpy pytest tiktoken torch && pytest tests/ -q
```

CI (`.github/workflows/ci.yml`) runs all four, plus the `graph-agents` demos.

## Where this came from

Commit history from each original repo is preserved under its folder.

| Folder | Original repo |
|---|---|
| `graph-agents/` | `sugeerth/Self-improving-graph-agents-` |
| `rule-evolution/` | `sugeerth/rsi-agents` |
| `rag-search/` | `sugeerth/ares` |
| `training-loop/` | `sugeerth/self-learning-llm-training` |

Clone commands and links inside `rule-evolution/` and `training-loop/` still point at the
original public repos.

## License

MIT. See [LICENSE](LICENSE).
