"""The RSI orchestration loop.

Splits a labeled task into train/validation, seeds a population with the
Proposer, then runs generations of: Verify -> Critic -> Mutator -> Archivist,
with the Meta agent optionally retuning the search whenever progress stalls
(``use_meta`` / ``fixed_budget`` expose this for the ablation). Returns a
``RunReport`` whose ``val_f1_curve`` is the honest, never-optimized
generalization trajectory.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .agents import (
    ArchivistAgent,
    CriticAgent,
    MetaAgent,
    MutatorAgent,
    ProposerAgent,
    Scored,
    SearchParams,
    VerifierAgent,
)
from .datasets import Task


@dataclass
class RunReport:
    task: str
    generations: int
    champion: Optional[Scored]
    val_f1_curve: List[float] = field(default_factory=list)
    train_f1_curve: List[float] = field(default_factory=list)
    meta_interventions: List[str] = field(default_factory=list)
    evaluations: int = 0
    used_llm: bool = False

    @property
    def baseline_val_f1(self) -> float:
        return self.val_f1_curve[0] if self.val_f1_curve else 0.0

    @property
    def final_val_f1(self) -> float:
        return self.champion.val_f1 if self.champion else 0.0

    @property
    def improvement(self) -> float:
        return self.final_val_f1 - self.baseline_val_f1


def _split(task: Task, val_frac: float, rng: random.Random) -> Tuple[Tuple, Tuple]:
    """Stratified split that guarantees the *train* side keeps at least one
    positive and one negative, so the Proposer can always seed from positives
    and the metric is well defined."""
    pos = list(task.positives)
    neg = list(task.hard_negatives)
    rng.shuffle(pos)
    rng.shuffle(neg)

    def cut(items):
        # at least one stays in train; the rest split by val_frac
        n_val = min(len(items) - 1, int(round(len(items) * val_frac)))
        return items[:n_val], items[n_val:]  # (val, train)

    pv, pt = cut(pos)
    nv, nt = cut(neg)
    train = [(s, True) for s in pt] + [(s, False) for s in nt]
    val = [(s, True) for s in pv] + [(s, False) for s in nv]
    rng.shuffle(train)
    rng.shuffle(val)
    tx, ty = [r[0] for r in train], [r[1] for r in train]
    vx, vy = [r[0] for r in val], [r[1] for r in val]
    return (tx, ty), (vx, vy)


class RSIEngine:
    def __init__(
        self,
        generations: int = 16,
        val_frac: float = 0.3,
        seed: int = 0,
        use_llm: bool = False,
        archive_capacity: int = 8,
        use_meta: bool = True,
        fixed_budget: Optional[int] = None,
        verbose: bool = False,
    ):
        self.generations = generations
        self.val_frac = val_frac
        self.seed = seed
        self.use_llm = use_llm
        self.archive_capacity = archive_capacity
        # use_meta=False disables the adaptive search controller (ablation);
        # fixed_budget pins a constant mutation budget for fair comparison.
        self.use_meta = use_meta
        self.fixed_budget = fixed_budget
        self.verbose = verbose

    def run(self, task: Task) -> RunReport:
        rng = random.Random(self.seed)
        train, val = _split(task, self.val_frac, rng)
        train_pos = [x for x, y in zip(*train) if y]

        proposer = ProposerAgent(train_pos, [x for x, y in zip(*train) if not y], rng, use_llm=self.use_llm)
        verifier = VerifierAgent(train, val)
        critic = CriticAgent(train)
        mutator = MutatorAgent(rng, train_pos)
        archivist = ArchivistAgent(capacity=self.archive_capacity)
        meta = MetaAgent(patience=2)
        params = SearchParams()
        if self.fixed_budget is not None:
            params.mutation_budget = self.fixed_budget

        # --- generation 0: seed --------------------------------------------
        seeds = verifier.score_many(proposer.seed(k=12))
        archivist.update(seeds)
        report = RunReport(task=task.name, generations=self.generations, champion=archivist.champion, used_llm=self.use_llm)
        if archivist.champion is None:
            return report  # degenerate (should not happen with valid data)
        report.val_f1_curve.append(archivist.champion.val_f1)
        report.train_f1_curve.append(archivist.champion.train_f1)
        if self.verbose:
            self._log(0, archivist.champion, params)

        # --- generations 1..N ----------------------------------------------
        for gen in range(1, self.generations + 1):
            hints, _ = critic.diagnose(archivist.champion.pattern)
            elites = archivist.archive[: params.beam_width]
            children = mutator.breed(elites, hints, params.mutation_budget)
            scored = verifier.score_many(children)
            archivist.update(scored)

            champ = archivist.champion
            if self.use_meta:
                params = meta.reflect(champ.fitness, params, gen)
            report.val_f1_curve.append(champ.val_f1)
            report.train_f1_curve.append(champ.train_f1)
            if self.verbose:
                self._log(gen, champ, params)

        report.champion = archivist.champion
        report.meta_interventions = meta.interventions
        report.evaluations = verifier.evaluations
        return report

    @staticmethod
    def _log(gen: int, champ: Scored, params: SearchParams) -> None:
        print(
            f"  gen {gen:2d} | val_f1={champ.val_f1:.3f} train_f1={champ.train_f1:.3f} "
            f"| budget={params.mutation_budget} beam={params.beam_width} | {champ.pattern}"
        )
