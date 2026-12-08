"""Summarise results/*.json and embed the summary in index.html.

    python report.py

Writes results/summary.json (means and standard deviations across seeds) and
replaces the data block in index.html, so the page always shows the numbers
that the last training run produced.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from tasks import REWARDS, TRAIN_LENGTHS
from train_cpu import MODES

HERE = Path(__file__).parent
START, END = "/*DATA-START*/", "/*DATA-END*/"
METRICS = {"id_full": ("in_dist", "full_trace"), "id_final": ("in_dist", "final_answer"),
           "ood_full": ("out_dist", "full_trace"), "ood_final": ("out_dist", "final_answer")}


def summarise() -> dict:
    summary: dict = {"rewards": {}}
    for reward in REWARDS:
        path = HERE / "results" / f"{reward}.json"
        if not path.exists():
            continue
        runs = json.loads(path.read_text())["runs"]
        summary["steps"] = [point["step"] for point in runs[0]["curve"]]
        summary["rollouts_per_run"] = runs[0]["rollouts"]
        summary["runs"] = summary.get("runs", 0) + len(runs)
        summary["rewards"][reward] = {}
        for mode in MODES:
            group = [run for run in runs if run["mode"] == mode]
            if not group:
                continue
            final = {}
            for name, (split, metric) in METRICS.items():
                values = [run["final"][split][metric] for run in group]
                spread = statistics.stdev(values) if len(values) > 1 else 0.0
                final[name] = [round(statistics.mean(values), 4), round(spread, 4)]
            curve = [round(statistics.mean(run["curve"][i]["in_dist"]["full_trace"] for run in group), 4)
                     for i in range(len(summary["steps"]))]
            total = sum(sum(run["picks"].values()) for run in group)
            lengths = [round(sum(count for run in group for arm, count in run["picks"].items()
                                 if arm.endswith(f":{length}")) / total, 4) for length in TRAIN_LENGTHS]
            summary["rewards"][reward][mode] = {"seeds": len(group), "final": final,
                                                "curve": curve, "lengths": lengths}
    return summary


def main() -> None:
    summary = summarise()
    (HERE / "results" / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    page = HERE / "index.html"
    html = page.read_text()
    head, rest = html.split(START)
    _, tail = rest.split(END)
    page.write_text(f"{head}{START}\nconst DATA = {json.dumps(summary)};\n{END}{tail}")
    print(f"summarised {summary['runs']} runs into results/summary.json and index.html")


if __name__ == "__main__":
    main()
