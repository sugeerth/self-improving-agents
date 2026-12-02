"""Command line entry point.

    python -m rsi_agents.cli --task email --verbose
    python -m rsi_agents.cli --all
    python -m rsi_agents.cli --task ipv4 --llm        # uses Claude if key present
"""

from __future__ import annotations

import argparse
import sys

from . import llm
from .datasets import TASKS, make_task
from .engine import RSIEngine


def _sparkline(values):
    if not values:
        return ""
    blocks = "▁▂▃▄▅▆▇█"
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return blocks[-1] * len(values)
    return "".join(blocks[min(len(blocks) - 1, int((v - lo) / (hi - lo) * (len(blocks) - 1)))] for v in values)


def run_one(name: str, args) -> dict:
    task = make_task(name, n_per_class=args.n, seed=args.data_seed)
    engine = RSIEngine(
        generations=args.generations,
        seed=args.seed,
        use_llm=args.llm,
        use_meta=not args.no_meta,
        fixed_budget=args.fixed_budget,
        verbose=args.verbose,
    )
    if args.verbose:
        print(f"\n=== {name}: {task.description} "
              f"({len(task.positives)} pos / {len(task.hard_negatives)} neg) ===")
    rep = engine.run(task)
    c = rep.champion
    if c is None:
        print(f"{name:9s} | degenerate task (no champion) — try a larger --n")
        return {"task": name, "improvement": 0.0, "final": 0.0}
    print(
        f"{name:9s} | baseline F1 {rep.baseline_val_f1:5.3f} -> final F1 {rep.final_val_f1:5.3f} "
        f"(+{rep.improvement:5.3f}) {_sparkline(rep.val_f1_curve)} "
        f"| P={c.precision:.2f} R={c.recall:.2f} | {c.pattern}"
    )
    if args.verbose and rep.meta_interventions:
        for line in rep.meta_interventions:
            print(f"    [meta] {line}")
    return {"task": name, "improvement": rep.improvement, "final": rep.final_val_f1}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="RSI-Agents: self-improving rule synthesis")
    p.add_argument("--task", choices=sorted(TASKS), help="run a single task")
    p.add_argument("--all", action="store_true", help="run every task")
    p.add_argument("--generations", type=int, default=16)
    p.add_argument("--n", type=int, default=120, help="examples per class")
    p.add_argument("--seed", type=int, default=0, help="search seed")
    p.add_argument("--data-seed", type=int, default=0, help="data-generation seed")
    p.add_argument("--llm", action="store_true", help="let Claude propose (needs ANTHROPIC_API_KEY)")
    p.add_argument("--no-meta", action="store_true", help="disable the adaptive Meta controller (ablation)")
    p.add_argument("--fixed-budget", type=int, default=None, help="pin a constant mutation budget")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)

    if args.llm and not llm.claude_available():
        print("[warn] --llm set but Claude unavailable; using local agents.", file=sys.stderr)

    if not args.task and not args.all:
        args.all = True

    names = [args.task] if args.task else sorted(TASKS)
    results = [run_one(n, args) for n in names]

    if len(results) > 1:
        avg = sum(r["improvement"] for r in results) / len(results)
        avg_final = sum(r["final"] for r in results) / len(results)
        print(f"\nmean improvement +{avg:.3f} | mean final F1 {avg_final:.3f} over {len(results)} tasks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
