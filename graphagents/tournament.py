"""Population-based training (PBT-lite) over graph hyperparameters.

The self-improvement loop has hyperparameters of its own — learning rate,
routing temperature, plasticity, rewire rate. Instead of hand-tuning them,
run a *tournament*: a population of candidates trains in parallel worlds,
each with its own hyperparameters and its own learned graph state. Every
generation, the bottom half of the population is replaced by copies of the
top half — inheriting the winner's *learned graph state* (exploit) with
*perturbed hyperparameters* (explore).

This is meta-optimization: the improvement loop optimizes the graph; the
tournament optimizes the improvement loop.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from .agent import Task
from .graph import AgentGraph
from .improvement import SelfImprovementLoop
from .persistence import apply_state, graph_state
from .runtime import GraphRuntime, RunTrace

Evaluator = Callable[[RunTrace], float]

RUNTIME_PARAMS = {"temperature", "ucb_c", "replay_probability", "pagerank_bias"}
LOOP_PARAMS = {
    "learning_rate",
    "plasticity",
    "rewire_probability",
    "prune_threshold",
    "baseline_rate",
}


@dataclass
class Candidate:
    params: dict[str, float]
    state: dict | None = None
    score: float = 0.0
    lineage: int = 0


@dataclass
class TournamentResult:
    best: Candidate
    generations: list[list[Candidate]] = field(default_factory=list)


class Tournament:
    def __init__(
        self,
        graph_factory: Callable[[], AgentGraph],
        evaluator_factory: Callable[[AgentGraph], Evaluator],
        tasks: list[Task],
        param_space: dict[str, tuple[float, float]],
        population: int = 6,
        epochs_per_generation: int = 4,
        mode: str = "advantage",
        strategy: str = "softmax",
        seed: int | None = None,
    ):
        if population < 2:
            raise ValueError("population must be at least 2")
        unknown = set(param_space) - RUNTIME_PARAMS - LOOP_PARAMS
        if unknown:
            raise ValueError(f"unknown params: {sorted(unknown)}")
        self.graph_factory = graph_factory
        self.evaluator_factory = evaluator_factory
        self.tasks = tasks
        self.param_space = param_space
        self.population = population
        self.epochs_per_generation = epochs_per_generation
        self.mode = mode
        self.strategy = strategy
        self.rng = random.Random(seed)

    # ---- candidate lifecycle ------------------------------------------

    def _sample_params(self) -> dict[str, float]:
        return {
            name: self.rng.uniform(low, high)
            for name, (low, high) in self.param_space.items()
        }

    def _perturb(self, params: dict[str, float]) -> dict[str, float]:
        out = {}
        for name, value in params.items():
            low, high = self.param_space[name]
            out[name] = min(high, max(low, value * self.rng.uniform(0.8, 1.25)))
        return out

    def _train_candidate(self, candidate: Candidate, generation: int) -> None:
        graph = self.graph_factory()
        if candidate.state is not None:
            apply_state(graph, candidate.state)
        seed = self.rng.randrange(1 << 30)
        runtime_kwargs = {
            k: v for k, v in candidate.params.items() if k in RUNTIME_PARAMS
        }
        loop_kwargs = {k: v for k, v in candidate.params.items() if k in LOOP_PARAMS}
        runtime = GraphRuntime(graph, strategy=self.strategy, seed=seed, **runtime_kwargs)
        loop = SelfImprovementLoop(
            runtime,
            self.evaluator_factory(graph),
            mode=self.mode,
            seed=seed,
            **loop_kwargs,
        )
        history = loop.train(self.tasks, epochs=self.epochs_per_generation, verbose=False)
        tail = history[-2:] if len(history) >= 2 else history
        candidate.score = sum(s.mean_reward for s in tail) / len(tail)
        candidate.state = graph_state(graph)

    # ---- the tournament ------------------------------------------------

    def run(self, generations: int = 4, verbose: bool = True) -> TournamentResult:
        candidates = [
            Candidate(params=self._sample_params(), lineage=i)
            for i in range(self.population)
        ]
        result = TournamentResult(best=candidates[0])

        for generation in range(generations):
            for candidate in candidates:
                self._train_candidate(candidate, generation)
            candidates.sort(key=lambda c: -c.score)
            result.generations.append([
                Candidate(dict(c.params), None, c.score, c.lineage) for c in candidates
            ])
            if verbose:
                top = candidates[0]
                print(
                    f"gen {generation}: best {top.score:.3f} (lineage {top.lineage}) "
                    f"params {{{', '.join(f'{k}={v:.2f}' for k, v in sorted(top.params.items()))}}}"
                )
            # Exploit + explore: bottom half inherits top half's learned
            # state with perturbed hyperparameters.
            half = self.population // 2
            for loser_idx in range(self.population - half, self.population):
                winner = candidates[loser_idx - (self.population - half)]
                loser = candidates[loser_idx]
                loser.params = self._perturb(winner.params)
                loser.state = dict(winner.state) if winner.state else None
                loser.lineage = winner.lineage

        result.best = candidates[0]
        return result
