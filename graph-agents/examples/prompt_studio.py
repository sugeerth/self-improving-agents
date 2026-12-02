"""The prompt-first API: an A/B test that never has to end.

Most prompt work is not "design a multi-agent graph". It is "here are
four versions of one prompt, which should production use?" The usual
answer is an A/B test: split traffic, wait, read a p-value, pick a
winner, delete the losers, and repeat the whole ritual when the model
changes underneath you.

This is that job, done as a bandit over a graph:

1. Traffic shifts toward whatever is winning *while* the test runs, so
   the losing prompt stops costing you real requests.
2. The winner can be conditional. When variant A wins on code questions
   and B wins on prose, an A/B test reports "no significant difference"
   and picks one; contextual routing sends each input to the one that
   wins on it, and beats *both* fixed choices.
3. Nothing concludes. An edited prompt, a swapped model, drifting
   traffic — all handled by the same mechanism, with no restart.

Run:  python -m examples.prompt_studio
"""

from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path

from graphagents.adapters import FileAdapter, StudioSync
from graphagents.prompts import PromptRouter, PromptSet, PromptVariant
from graphagents.service import PromptService

RULE = "=" * 72


# --------------------------------------------------------------------------
# 1. The basic loop: route, feedback, stats
# --------------------------------------------------------------------------

def demo_basics() -> None:
    print(RULE)
    print("1. FOUR VERSIONS OF ONE PROMPT — traffic follows the winner")
    print(RULE)

    prompts = PromptSet("summarize", [
        PromptVariant("terse", "Summarize in one sentence: {text}"),
        PromptVariant("bullets", "Summarize as bullet points: {text}"),
        PromptVariant("detailed", "Summarize with key points and context: {text}"),
        PromptVariant("headline", "Write a headline for: {text}"),
    ])
    router = PromptRouter(prompts, execute=False, strategy="ucb", seed=0)

    # Stand-in for a human rating, a regression suite, or a thumbs-up.
    quality = {"terse": 0.45, "bullets": 0.82, "detailed": 0.63, "headline": 0.30}
    rng = random.Random(0)
    calls = 400
    checkpoints = {}
    for i in range(calls):
        result = router.route({"text": f"article number {i}"})
        router.feedback(result.run_id, rng.gauss(quality[result.variant_id], 0.12))
        if i + 1 in (50, 400):
            checkpoints[i + 1] = {s.variant_id: s.uses for s in router.stats()}

    print(f"\n   {calls} calls, true quality: {quality}\n")
    print(f"   {'variant':10} {'uses':>6} {'mean reward':>22} {'failures':>9}")
    for stat in router.stats():
        print(f"   {stat.variant_id:10} {stat.uses:6} {str(stat.interval):>22} "
              f"{stat.failures:9}")

    leader = router.leader()
    print(f"\n   leader: {leader.variant_id if leader else 'too early to call'}")
    print(f"   after   50 calls, uses: {checkpoints[50]}")
    print(f"   after  400 calls, uses: {checkpoints[400]}")
    wasted = calls - checkpoints[400]["bullets"]
    print(f"   A 50/50/50/50 split would have sent {calls * 3 // 4} calls to a "
          f"worse prompt; this sent {wasted}.")


# --------------------------------------------------------------------------
# 2. The interesting case: the winner depends on the input
# --------------------------------------------------------------------------

CODE = [
    "fix the python bug in this parser", "write a sql query for monthly revenue",
    "refactor this function to be pure", "debug the stack trace below",
    "why does this async code deadlock", "optimize this nested loop",
]
PROSE = [
    "write a poem about winter rain", "draft an email to the whole team",
    "summarize this essay for a newsletter", "write a short story opening",
    "rewrite this paragraph more warmly", "draft a blog post introduction",
]
HELD_OUT = [
    ("code", "optimize the sql query in this loop"),
    ("code", "debug this python function"),
    ("code", "refactor the parser to be pure"),
    ("prose", "write an essay about winter"),
    ("prose", "draft a short warm email"),
    ("prose", "rewrite this story opening"),
]


def _quality(kind: str, variant_id: str, rng: random.Random) -> float:
    """Each prompt is good at one thing. Neither is good at both."""
    return rng.gauss(0.90 if variant_id == kind else 0.25, 0.08)


def demo_contextual() -> None:
    print()
    print(RULE)
    print("2. WHEN THERE IS NO GLOBAL WINNER — routing per input, not per test")
    print(RULE)

    prompts = PromptSet("answer", [
        PromptVariant("code", "You are a senior engineer. Answer precisely.\n\n{q}"),
        PromptVariant("prose", "You are an editor with a warm voice.\n\n{q}"),
    ])
    calls = 600

    def stream(seed: int):
        rng = random.Random(seed)
        for _ in range(calls):
            kind = rng.choice(["code", "prose"])
            yield kind, rng.choice(CODE if kind == "code" else PROSE)

    # Three policies on the identical traffic and identical noise draws.
    results: dict[str, float] = {}
    for name in ("always code", "always prose", "random", "contextual router"):
        rng = random.Random(99)
        router = (
            PromptRouter(prompts, execute=False, strategy="contextual",
                         context_alpha=0.5, seed=0)
            if name == "contextual router" else None
        )
        picker = random.Random(7)
        total = 0.0
        for kind, question in stream(seed=1):
            if router is not None:
                result = router.route({"q": question})
                chosen = result.variant_id
            elif name == "random":
                chosen = picker.choice(["code", "prose"])
            else:
                chosen = name.split()[1]
            reward = _quality(kind, chosen, rng)
            total += reward
            if router is not None:
                router.feedback(result.run_id, reward)
        results[name] = total / calls
        if router is not None:
            learned = router

    print(f"\n   {calls} calls, 50/50 code and prose traffic\n")
    print(f"   {'policy':22} {'mean reward':>12}")
    for name, mean in sorted(results.items(), key=lambda kv: -kv[1]):
        print(f"   {name:22} {mean:12.3f}")

    best_fixed = max(results["always code"], results["always prose"])
    lift = (results["contextual router"] - best_fixed) / best_fixed
    print(f"\n   Routing beats the best fixed prompt by {lift:+.0%}.")

    print("\n   Held-out inputs — none of these strings appeared in training:")
    correct = 0
    for kind, question in HELD_OUT:
        picked = learned.best_for({"q": question})
        correct += picked == kind
        mark = "ok " if picked == kind else "MISS"
        print(f"     [{mark}] {question:40} -> {picked}")
    print(f"   {correct}/{len(HELD_OUT)} routed to the prompt that is actually better.")

    print(f"\n   leader(): {learned.leader()}")
    print("   None is the correct answer here — neither prompt wins overall, and")
    print("   an A/B test that reported one would be reporting an artifact.")


# --------------------------------------------------------------------------
# 3. Plugging into a prompt studio
# --------------------------------------------------------------------------

def demo_studio() -> None:
    print()
    print(RULE)
    print("3. PLUGGING INTO A PROMPT STUDIO — and surviving an edit")
    print(RULE)

    with tempfile.TemporaryDirectory() as tmp:
        studio = Path(tmp)
        adapter = FileAdapter(studio)

        # Whatever your studio exports: here, one JSON file per prompt.
        PromptSet("summarize", [
            PromptVariant("terse", "Summarize in one sentence: {text}"),
            PromptVariant("bullets", "Summarize as bullet points: {text}"),
        ]).save(adapter.path_for("summarize"))

        sync = StudioSync(adapter, "summarize", execute=False, strategy="ucb", seed=0)
        print(f"\n   pulled from the studio: {sync.refresh()}")

        rng = random.Random(0)
        for i in range(300):
            result = sync.ensure().route({"text": f"article {i}"})
            mean = 0.82 if result.variant_id == "bullets" else 0.45
            sync.ensure().feedback(result.run_id, rng.gauss(mean, 0.1))
        print(f"   after 300 calls, best prompt: {sync.ensure().best_for({'text': 'x'})}")
        earned = {s.variant_id: s.uses for s in sync.ensure().stats()}

        # Now a human edits one prompt in the studio and we re-pull.
        PromptSet("summarize", [
            PromptVariant("terse", "Summarize in one sentence: {text}"),
            PromptVariant("bullets", "Summarize as at most five bullet points: {text}"),
        ]).save(adapter.path_for("summarize"))

        change = sync.refresh()
        print(f"\n   someone edited a prompt; re-pulled: {change}")
        for stat in sync.ensure().stats():
            print(f"     {stat.variant_id:10} uses={stat.uses:4}  mean={stat.mean_reward:.3f}")
        print(f"   'bullets' is back to zero. Its {earned['bullets']} observations were")
        print("   measured on text that no longer exists; crediting them to the new")
        print("   prompt would report a result nobody ever observed. 'terse' keeps")
        print("   its history, because its text did not change.")

        payload = sync.publish()
        written = json.loads((studio / "summarize.results.json").read_text())
        print(f"\n   published back to the studio -> summarize.results.json")
        print(f"   leader: {written['leader']} — no winner while a variant is untried;")
        print("   the edited prompt has to earn its place back.")
        assert payload == written


# --------------------------------------------------------------------------
# 4. The HTTP surface
# --------------------------------------------------------------------------

def demo_service() -> None:
    print()
    print(RULE)
    print("4. THE HTTP API — two calls, from any language")
    print(RULE)

    service = PromptService(default_strategy="ucb")
    service.register(PromptSet("classify", [
        PromptVariant("direct", "Classify this ticket: {ticket}"),
        PromptVariant("cot", "Think step by step, then classify this ticket: {ticket}"),
    ]))

    decision = service.route("classify", {"ticket": "my card was charged twice"})
    print("\n   POST /v1/prompt_sets/classify/route")
    print(f'        {{"variables": {{"ticket": "my card was charged twice"}}}}')
    print(f"   -> {json.dumps({k: decision[k] for k in ('run_id', 'variant_id', 'prompt')})}")

    ack = service.feedback(decision["run_id"], 0.9)
    print("\n   POST /v1/feedback")
    print(f'        {{"run_id": "{decision["run_id"]}", "reward": 0.9}}')
    print(f"   -> {json.dumps(ack)}")

    print("\n   Your platform still executes the prompt and owns the API key.")
    print("   This only answers 'which variant' and learns from what you send back.")
    print("   Start it with:  python -m graphagents.service --prompt-set my.json")


def main() -> None:
    demo_basics()
    demo_contextual()
    demo_studio()
    demo_service()
    print()
    print("The unit is a prompt. The graph is underneath, doing the learning.")


if __name__ == "__main__":
    main()
