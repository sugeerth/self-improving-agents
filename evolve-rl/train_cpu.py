"""Train a small reasoning policy with a GRPO-style update and a chosen curriculum.

    python train_cpu.py --steps 3000 --seeds 0 1 2 --reward positional --out results

Four curricula are compared under the same rollout budget:

    uniform     every (skill, length) arm equally often
    difficulty  bandit rewarded for arms the solver gets right about half the time
    progress    bandit rewarded by the measured drop in reference loss after the update
    alignment   bandit rewarded by the cosine between the task gradient and the
                reference gradient, measured before the update
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from curriculum import ARMS, BanditCurriculum, UniformCurriculum
from tasks import MOD, OOD_LENGTHS, OPS, REWARDS, SKILLS, TRAIN_LENGTHS, Task, sample

MODES = ("uniform", "difficulty", "progress", "alignment")
OP_INDEX = {op: i for i, op in enumerate(OPS)}
ENTROPY_BONUS = 0.05


class Policy(nn.Module):
    """Predicts the next value from (current value, operation, operand)."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(MOD + len(OPS) + MOD, hidden), nn.ReLU(), nn.Linear(hidden, MOD))

    def forward(self, value: torch.Tensor, op: torch.Tensor, operand: torch.Tensor) -> torch.Tensor:
        features = torch.cat(
            [F.one_hot(value, MOD), F.one_hot(op, len(OPS)), F.one_hot(operand, MOD)], dim=-1
        ).float()
        return self.net(features)


def encode(tasks: list[Task]) -> dict[str, torch.Tensor]:
    """Stack same-length tasks into tensors."""
    return {
        "start": torch.tensor([t.start for t in tasks]),
        "op": torch.tensor([[OP_INDEX[op] for op, _ in t.steps] for t in tasks]),
        "operand": torch.tensor([[k for _, k in t.steps] for t in tasks]),
        "trace": torch.tensor([t.trace() for t in tasks]),
    }


def rollout(policy: Policy, batch: dict[str, torch.Tensor], greedy: bool = False):
    """Answer every task step by step, feeding each prediction into the next step.

    Returns the predicted traces, the summed log-probability of each one, and
    the mean entropy of the step distributions.
    """
    value = batch["start"]
    log_prob = torch.zeros(len(value))
    entropy = torch.zeros(())
    predictions = []
    for t in range(batch["op"].shape[1]):
        logits = policy(value, batch["op"][:, t], batch["operand"][:, t])
        if greedy:
            value = logits.argmax(dim=-1)
        else:
            dist = torch.distributions.Categorical(logits=logits)
            value = dist.sample()
            log_prob = log_prob + dist.log_prob(value)
            entropy = entropy + dist.entropy().mean()
        predictions.append(value)
    return torch.stack(predictions, dim=1), log_prob, entropy / len(predictions)


def apply_ops(value: torch.Tensor, op: torch.Tensor, operand: torch.Tensor) -> torch.Tensor:
    """Tensor form of tasks.apply, using the operation order in OPS."""
    results = torch.stack([value + operand, value - operand, value * operand], dim=-1) % MOD
    return results.gather(-1, op.unsqueeze(-1)).squeeze(-1)


def rewards(predictions: torch.Tensor, batch: dict[str, torch.Tensor], kind: str,
            exact_weight: float = 0.7) -> torch.Tensor:
    """Tensor form of tasks.reward."""
    exact = (predictions == batch["trace"]).all(dim=1).float()
    if kind == "sparse":
        return exact
    if kind == "positional":
        credit = predictions == batch["trace"]
    else:
        previous = torch.cat([batch["start"].unsqueeze(1), predictions[:, :-1]], dim=1)
        credit = predictions == apply_ops(previous, batch["op"], batch["operand"])
    return exact_weight * exact + (1.0 - exact_weight) * credit.float().mean(dim=1)


def grpo_loss(policy: Policy, batch: dict[str, torch.Tensor], group: int, reward_kind: str,
              entropy_bonus: float = ENTROPY_BONUS):
    """Group-relative policy gradient.

    Each task is answered `group` times. A rollout's advantage is its reward
    relative to the other rollouts of the same task:

        A_i = (R_i - mean(R)) / (std(R) + eps)

    One gradient step is taken per batch, so the PPO-style ratio clip used by
    GRPO would never bind and is left out. A small entropy bonus keeps the policy
    exploring: without it, it turns confidently wrong on some inputs and every
    rollout in a group then earns the same reward, which gives no gradient.
    """
    repeated = {key: value.repeat_interleave(group, dim=0) for key, value in batch.items()}
    predictions, log_prob, entropy = rollout(policy, repeated)
    reward = rewards(predictions, repeated, reward_kind).view(-1, group)
    advantage = (reward - reward.mean(dim=1, keepdim=True)) / (reward.std(dim=1, keepdim=True) + 1e-6)
    loss = -(advantage.detach().view(-1) * log_prob).mean() - entropy_bonus * entropy
    solved = (predictions == repeated["trace"]).all(dim=1).float().mean().item()
    return loss, solved


def reference_steps(rng: random.Random, per_arm: int) -> dict[str, torch.Tensor]:
    """Every step of the reference tasks, flattened, with the true previous value as input."""
    value, op, operand, target = [], [], [], []
    for skill, length in ARMS:
        for _ in range(per_arm):
            task = sample(skill, length, "reference", rng)
            previous = task.start
            for (name, k), answer in zip(task.steps, task.trace()):
                value.append(previous), op.append(OP_INDEX[name]), operand.append(k), target.append(answer)
                previous = answer
    return {key: torch.tensor(data) for key, data in
            {"value": value, "op": op, "operand": operand, "target": target}.items()}


def reference_loss(policy: Policy, ref: dict[str, torch.Tensor]) -> torch.Tensor:
    return F.cross_entropy(policy(ref["value"], ref["op"], ref["operand"]), ref["target"])


def flat_grad(loss: torch.Tensor, policy: Policy) -> torch.Tensor:
    grads = torch.autograd.grad(loss, list(policy.parameters()), retain_graph=True)
    return torch.cat([g.reshape(-1) for g in grads])


def test_batches(lengths: tuple[int, ...], per_arm: int, seed: int) -> list[dict[str, torch.Tensor]]:
    rng = random.Random(seed)
    return [encode([sample(skill, length, "test", rng) for _ in range(per_arm)])
            for skill in SKILLS for length in lengths]


@torch.no_grad()
def evaluate(policy: Policy, batches: list[dict[str, torch.Tensor]]) -> dict[str, float]:
    """Greedy accuracy on held-out tasks: the whole trace, and the final answer only."""
    full, final, total = 0.0, 0.0, 0
    for batch in batches:
        predictions, _, _ = rollout(policy, batch, greedy=True)
        correct = predictions == batch["trace"]
        full += correct.all(dim=1).sum().item()
        final += correct[:, -1].sum().item()
        total += len(correct)
    return {"full_trace": full / total, "final_answer": final / total}


def train(mode: str, seed: int, steps: int, reward_kind: str = "positional", batch_size: int = 16,
          group: int = 8, lr: float = 3e-3, eval_every: int = 50) -> dict:
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode}")
    if reward_kind not in REWARDS:
        raise ValueError(f"unknown reward: {reward_kind}")
    rng = random.Random(seed)
    torch.manual_seed(seed)
    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    curriculum = UniformCurriculum(rng) if mode == "uniform" else BanditCurriculum(rng)
    ref = reference_steps(random.Random(10_000 + seed), per_arm=8)
    in_dist = test_batches(TRAIN_LENGTHS, per_arm=30, seed=20_000)
    out_dist = test_batches(OOD_LENGTHS, per_arm=30, seed=30_000)

    def snapshot(step: int) -> dict:
        with torch.no_grad():
            loss = reference_loss(policy, ref).item()
        return {"step": step, "reference_loss": loss,
                "in_dist": evaluate(policy, in_dist), "out_dist": evaluate(policy, out_dist)}

    curve = [snapshot(0)]
    picks = {f"{skill}:{length}": 0 for skill, length in ARMS}
    progress_scale = 1e-8
    for step in range(1, steps + 1):
        arm = curriculum.select()
        picks[f"{arm[0]}:{arm[1]}"] += 1
        batch = encode([sample(arm[0], arm[1], "train", rng) for _ in range(batch_size)])
        loss, solved = grpo_loss(policy, batch, group, reward_kind)

        signal = 0.0
        if mode == "difficulty":
            signal = 1.0 - abs(2.0 * solved - 1.0)
        elif mode == "alignment":
            task_grad = flat_grad(loss, policy)
            ref_grad = flat_grad(reference_loss(policy, ref), policy)
            signal = F.cosine_similarity(task_grad, ref_grad, dim=0).item()
        elif mode == "progress":
            with torch.no_grad():
                before = reference_loss(policy, ref).item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if mode == "progress":
            with torch.no_grad():
                drop = before - reference_loss(policy, ref).item()
            progress_scale = max(progress_scale * 0.99, abs(drop))
            signal = drop / progress_scale
        curriculum.update(arm, signal)

        if step % eval_every == 0 or step == steps:
            curve.append(snapshot(step))

    return {"mode": mode, "seed": seed, "reward": reward_kind,
            "rollouts": steps * batch_size * group, "picks": picks,
            "before": curve[0], "final": curve[-1], "curve": curve}


def summarize(runs: list[dict]) -> list[dict]:
    """Mean of the final metrics across seeds, per mode."""
    rows = []
    for mode in dict.fromkeys(run["mode"] for run in runs):
        group = [run for run in runs if run["mode"] == mode]

        def mean(split: str, metric: str, when: str = "final") -> float:
            return sum(run[when][split][metric] for run in group) / len(group)

        rows.append({"mode": mode, "seeds": len(group),
                     "before_full_trace": mean("in_dist", "full_trace", "before"),
                     "in_dist_full_trace": mean("in_dist", "full_trace"),
                     "in_dist_final_answer": mean("in_dist", "final_answer"),
                     "out_dist_full_trace": mean("out_dist", "full_trace"),
                     "out_dist_final_answer": mean("out_dist", "final_answer")})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--reward", default="positional", choices=REWARDS,
                        help="sparse: all or nothing; positional/local: add per-step credit")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    runs = [train(mode, seed, args.steps, args.reward)
            for mode in args.modes for seed in args.seeds]
    summary = summarize(runs)

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.reward}.json"
    path.write_text(json.dumps({"summary": summary, "runs": runs}) + "\n")

    print(f"{'curriculum':<11} {'full trace':>10} {'final':>7} {'OOD full':>9} {'OOD final':>10}")
    for row in summary:
        print(f"{row['mode']:<11} {row['in_dist_full_trace']:>10.1%} {row['in_dist_final_answer']:>7.1%} "
              f"{row['out_dist_full_trace']:>9.1%} {row['out_dist_final_answer']:>10.1%}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
