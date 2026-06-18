"""RSI-Agents: a multi-agent system that recursively self-improves
interpretable extraction rules (regexes) from labeled examples.

The package is fully self-contained (stdlib only). If ANTHROPIC_API_KEY is
set and the `anthropic` package is installed, the Proposer/Critic agents can
optionally delegate to Claude; otherwise deterministic local "brains" are used
so every run is exactly reproducible.
"""

from .engine import RSIEngine, RunReport
from .datasets import TASKS, make_task

__all__ = ["RSIEngine", "RunReport", "TASKS", "make_task"]
__version__ = "0.1.0"
