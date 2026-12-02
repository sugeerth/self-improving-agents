"""Run every task and print a before/after summary table.

    python3 examples/run_all.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsi_agents.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["--all", "--generations", "16"]))
