# EvolveRL

**Does choosing what to practise next make a reasoning agent learn faster?** A small policy learns
chains of modular arithmetic by reinforcement learning, while a curriculum decides which kind of
problem it trains on next. Four curricula and three reward designs are compared under the same
budget of practice attempts.

The full write-up with charts is live at **https://sugeerth.github.io/self-improving-agents/** (source: [`index.html`](index.html)).

## Results

60 runs: 4 curricula × 3 rewards × 5 seeds, 3,000 updates each (384,000 rollouts per run), CPU
only. Accuracy is the share of held-out problems where every step of the trace is right, mean ±
standard deviation across seeds. Every run starts near 2%.

| Curriculum | Sparse reward | Positional reward | Local reward |
|---|---|---|---|
| Uniform | 58.3% ± 6.7 | 52.9% ± 5.2 | 12.4% ± 0.2 |
| Difficulty | 28.7% ± 6.0 | 34.5% ± 6.8 | 24.1% ± 5.0 |
| Progress | 56.0% ± 4.2 | 50.6% ± 3.6 | 43.0% ± 15.9 |
| Alignment | 62.4% ± 4.3 | 52.6% ± 3.8 | 49.2% ± 2.2 |

What the numbers support:

- **No curriculum clearly beats uniform sampling** under the sparse or positional reward. The gaps
  between uniform, progress and alignment are about the size of the seed-to-seed spread.
- **Targeting 50% success backfires.** The difficulty curriculum spends 69-79% of its batches on
  one-step problems under those two rewards and ends well below the other three.
- **A gameable reward gets gamed, and a curriculum can limit the damage.** Paying for locally
  valid steps collapses the uniform run to 12.4% on every seed; the collapsed policy answers 0 on
  about three quarters of all steps. Under the same reward, the progress and alignment curricula
  reach 43-49%.
- **Longer chains are much harder.** On 6- and 8-step problems, never seen in training, the best
  setting gets 34.9% of traces fully right.

Raw runs are in `results/`; `results/summary.json` has the means used above.

## What this does not show

- The solver is a network with about 2,000 weights, not a language model. No LLM training script
  is included, so nothing here is evidence about LLMs.
- Runs are matched on rollouts, not compute. Progress and alignment do extra work per step.
- Five seeds per setting: read gaps smaller than the standard deviations as ties.
- The entropy bonus was chosen by looking at the uniform curriculum on one seed, then fixed.
- Why the local reward collapses is an interpretation; the measurement is the share of zeros.

## How it works

1. The curriculum picks an arm: one of four skills (add, subtract, multiply, mixed) at one of four
   chain lengths.
2. Sixteen problems are generated for that arm. A deterministic verifier knows each full trace.
3. The solver answers each problem eight times. An attempt's advantage is its reward relative to
   the other attempts at the same problem (the group-relative idea behind GRPO).
4. One policy-gradient step updates the solver.
5. The curriculum is told how useful the arm was.

| Curriculum | Signal fed back |
|---|---|
| `uniform` | none |
| `difficulty` | highest when about half the problems are solved |
| `progress` | drop in loss on a separate reference set after the update |
| `alignment` | cosine between the batch gradient and the reference gradient, before the update |

| Reward | A step earns credit when |
|---|---|
| `sparse` | never; only a fully correct trace scores |
| `positional` | it matches the true trace at that position |
| `local` | it is a correct operation on the solver's own previous value |

Training, reference and test problems are separated by hashing each problem's content.

## Files

| File | Responsibility |
|---|---|
| `tasks.py` | Generate problems, verify answers, score them, assign splits |
| `curriculum.py` | Uniform and bandit curricula behind one `select` / `update` interface |
| `train_cpu.py` | Policy, rollouts, the GRPO-style update, evaluation, the CLI |
| `report.py` | Summarise `results/` and refresh `index.html` |
| `test_evolverl.py` | 16 unit tests |

## Run it

```bash
pip install torch
python -m unittest -v
python train_cpu.py --steps 3000 --seeds 0 1 2 3 4 --reward sparse
python report.py
```

Each reward setting takes a few minutes on a laptop CPU.

## Background

The design borrows ideas from recent work on self-generated tasks with executable verification,
bandit curricula, rewarding a teacher by measured student improvement, and selecting tasks by
gradient alignment. It is a small-scale study in that spirit, not a reproduction of any paper.
