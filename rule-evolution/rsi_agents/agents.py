"""The agent team.

Each agent has a single responsibility. The engine wires them into a loop:

    Proposer  -> seed an initial population of candidate rules
    Verifier  -> score every candidate (train fitness, held-out F1, safety)
    Critic    -> diagnose the champion's failures into actionable hints
    Mutator   -> breed the next generation from elites, guided by hints
    Archivist -> keep the elite archive (memory across generations)
    Meta      -> watch the improvement curve and retune the *search itself*

The Meta agent operates one level up: when object-level progress stalls, it
retunes the search hyper-parameters (mutation budget, beam width). Whether that
adaptation actually helps is an empirical question answered by
``examples/ablation.py`` (on these tasks: roughly neutral vs a fixed budget).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from . import llm, regex_ops


@dataclass(frozen=True)
class Scored:
    pattern: str
    train_f1: float
    val_f1: float
    precision: float  # on validation
    recall: float     # on validation
    complexity: int

    @property
    def fitness(self) -> float:
        # Selection pressure uses TRAIN F1 (val is never optimized directly),
        # with a tiny simplicity tie-breaker so equally-good rules shrink.
        return self.train_f1 - 0.0005 * self.complexity


def _prf(preds: Sequence[bool], labels: Sequence[bool]) -> Tuple[float, float, float]:
    tp = sum(1 for p, y in zip(preds, labels) if p and y)
    fp = sum(1 for p, y in zip(preds, labels) if p and not y)
    fn = sum(1 for p, y in zip(preds, labels) if not p and y)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1


class VerifierAgent:
    """Scores candidates against the train and validation splits. Owns the
    only honest metric in the system (held-out F1) and rejects unsafe rules."""

    def __init__(self, train: Tuple[List[str], List[bool]], val: Tuple[List[str], List[bool]]):
        self.train_x, self.train_y = train
        self.val_x, self.val_y = val
        self.evaluations = 0  # number of candidate patterns actually scored

    def score(self, pattern: str) -> Optional[Scored]:
        self.evaluations += 1
        tr = regex_ops.safe_fullmatch_all(pattern, self.train_x)
        if tr is None:
            return None
        va = regex_ops.safe_fullmatch_all(pattern, self.val_x)
        if va is None:
            return None
        _, _, tf1 = _prf(tr, self.train_y)
        vp, vr, vf1 = _prf(va, self.val_y)
        return Scored(pattern, tf1, vf1, vp, vr, len(pattern))

    def score_many(self, patterns: Sequence[str]) -> List[Scored]:
        out: List[Scored] = []
        seen = set()
        for p in patterns:
            if p in seen:
                continue
            seen.add(p)
            s = self.score(p)
            if s is not None:
                out.append(s)
        return out


class ProposerAgent:
    """Generates the initial population from positive examples (and optionally
    Claude). Induction gives a deliberately weak gen-0 so improvement is real."""

    def __init__(self, positives: Sequence[str], negatives: Sequence[str], rng, use_llm: bool = True):
        self.positives = list(positives)
        self.negatives = list(negatives)
        self.rng = rng
        self.use_llm = use_llm

    def seed(self, k: int = 12) -> List[str]:
        # Deliberately weak gen-0: single-example templates only. The agents
        # must *discover* generalizations and alternations themselves, so the
        # improvement curve reflects real search, not a handed-over answer.
        cands: List[str] = []
        for ex in self.rng.sample(self.positives, min(k, len(self.positives))):
            cands.append(regex_ops.induce_from_example(ex))
        if self.use_llm:
            cands.extend(llm.propose_regexes(self.positives, self.negatives, None, n=4))
        return cands


class CriticAgent:
    """Inspects the champion's mistakes on the *train* split and turns them into
    structured hints the Mutator can act on."""

    def __init__(self, train: Tuple[List[str], List[bool]]):
        self.x, self.y = train

    def diagnose(self, pattern: str) -> Tuple[Dict[str, bool], str]:
        preds = regex_ops.safe_fullmatch_all(pattern, self.x)
        if preds is None:
            return {"needs_anchor": True}, "uncompilable/unsafe champion"
        fp = sum(1 for p, y in zip(preds, self.y) if p and not y)
        fn = sum(1 for p, y in zip(preds, self.y) if not p and y)
        anchored = pattern.startswith("^") and pattern.endswith("$")
        hints = {
            "too_loose": fp > fn,          # matches things it shouldn't -> tighten
            "too_strict": fn > fp,         # misses positives -> loosen
            "needs_anchor": not anchored,
        }
        msg = f"{fp} false-positives, {fn} false-negatives; anchored={anchored}"
        return hints, msg


class MutatorAgent:
    """Breeds the next generation from the elite archive under critic hints."""

    def __init__(self, rng, positives: Sequence[str]):
        self.rng = rng
        self.positives = list(positives)

    def breed(self, elites: Sequence[Scored], hints: Dict[str, bool], budget: int) -> List[str]:
        if not elites:
            return []
        children: List[str] = []
        patterns = [e.pattern for e in elites]
        for _ in range(budget):
            roll = self.rng.random()
            if roll < 0.5 or len(patterns) < 2:
                parent = self.rng.choice(patterns)
                children.append(regex_ops.mutate(parent, self.rng, hints))
            elif roll < 0.7:
                a, b = self.rng.sample(patterns, 2)
                children.append(regex_ops.crossover(a, b, self.rng))
            elif roll < 0.9:
                # assemble an alternation from two elites (self-built unions)
                a, b = self.rng.sample(patterns, 2)
                children.append(regex_ops.union(a, b))
            else:
                # exploration: fresh template from a random positive
                ex = self.rng.choice(self.positives)
                children.append(regex_ops.mutate(regex_ops.induce_from_example(ex), self.rng, hints))
        return children


class ArchivistAgent:
    """Keeps the top-k unique candidates by fitness — the system's memory."""

    def __init__(self, capacity: int = 8):
        self.capacity = capacity
        self.archive: List[Scored] = []

    def update(self, candidates: Sequence[Scored]) -> None:
        pool: Dict[str, Scored] = {c.pattern: c for c in self.archive}
        for c in candidates:
            if c.pattern not in pool or c.fitness > pool[c.pattern].fitness:
                pool[c.pattern] = c
        self.archive = sorted(pool.values(), key=lambda s: s.fitness, reverse=True)[: self.capacity]

    @property
    def champion(self) -> Optional[Scored]:
        return self.archive[0] if self.archive else None


@dataclass
class SearchParams:
    # starts equal to the small fixed budget so the adaptive policy is
    # identical to fixed-lo until it detects a plateau, then escalates.
    mutation_budget: int = 16
    beam_width: int = 8
    stagnation: int = 0


class MetaAgent:
    """Adaptive search controller. Watches the champion's train-fitness curve;
    while it improves it holds effort constant, and on a plateau it escalates
    (larger mutation budget, wider beam). It starts at the same budget as the
    cheap fixed baseline, so it never does much worse than fixed-lo.

    Honesty: see ``examples/ablation.py`` — on the bundled tasks this adaptive
    schedule does NOT beat a well-tuned fixed budget; it interpolates between a
    cheap and an expensive one. It is kept as a transparent, reported negative
    result, not as a headline win."""

    def __init__(self, patience: int = 2):
        self.patience = patience
        self.best_so_far = -1.0
        self.interventions: List[str] = []

    def reflect(self, champion_fitness: float, params: SearchParams, gen: int) -> SearchParams:
        improved = champion_fitness > self.best_so_far + 1e-9
        if improved:
            # progress is being made: keep the current (cheap) search effort,
            # just reset the patience counter. Never shrink budget mid-climb.
            self.best_so_far = champion_fitness
            params.stagnation = 0
            return params
        params.stagnation += 1
        if params.stagnation >= self.patience:
            # plateaued: spend more — wider beam, more mutations, forced
            # exploration — to escape the local optimum.
            params.mutation_budget = min(64, int(params.mutation_budget * 1.5))
            params.beam_width = min(16, params.beam_width + 2)
            params.stagnation = 0
            self.interventions.append(
                f"gen{gen}: plateau at fitness={champion_fitness:.3f} -> "
                f"budget={params.mutation_budget}, beam={params.beam_width}"
            )
        return params
