"""Regex representation, safe evaluation, and mutation/induction operators.

A *candidate* is just a regex string that is matched with ``fullmatch``. The
operators here let the agents (a) induce a starting rule from positive
examples and (b) mutate elite rules under critic guidance.

Safety: arbitrary evolved regexes can backtrack catastrophically. Two layers
guard against this. (1) ``is_safe`` *fails closed*: it rejects the exponential
shapes — a quantified group whose body itself contains a quantifier or an
alternation (``(a+)+``, ``(a|a)+``, ``(.*a){10}``), through arbitrary nesting.
(2) On the main thread, ``safe_fullmatch_all`` additionally arms a SIGALRM
wall-clock timer as defense-in-depth. Off the main thread SIGALRM is
unavailable, so we fall back to ``is_safe`` plus a hard cap on input length
(backtracking cost scales with input length) and *fail closed* — we do not run
an unguarded match. A rejected/timed-out candidate is scored 0, never hangs.
"""

from __future__ import annotations

import re
import signal
import threading
from dataclasses import dataclass
from typing import List, Optional, Sequence

# character classes the inducer/mutator can use, ordered specific -> general
CLASSES = [r"\d", r"[a-z]", r"[A-Z]", r"[a-zA-Z]", r"\w", r"."]

MAX_PATTERN_LEN = 400
# off the main thread (no SIGALRM) we refuse to evaluate against long inputs,
# since catastrophic backtracking cost grows with input length.
MAX_INPUT_LEN_NO_ALARM = 256

# a group followed by a quantifier ( + * ? or {..} ), capturing or non-capturing
_QUANTIFIED_GROUP = re.compile(r"\(((?:\?:)?[^()]*)\)\s*([+*?]|\{[\d,]+\})")


def _has_exponential_shape(pattern: str) -> bool:
    """True if any quantified group's body contains a quantifier or an
    alternation, examined through nesting. Repeatedly collapses the innermost
    group to an atom so an outer ``(...(...)+...)+`` is still caught."""
    p = pattern
    for _ in range(p.count("(") + 1):
        m = _QUANTIFIED_GROUP.search(p)
        if not m:
            # also collapse non-quantified innermost groups to expose nesting
            m2 = re.search(r"\((?:\?:)?[^()]*\)", p)
            if not m2:
                return False
            p = p[: m2.start()] + "X" + p[m2.end():]
            continue
        body = m.group(1)
        if any(c in body for c in "+*?{") or "|" in body:
            return True
        # safe quantified group -> collapse to a quantified atom and re-scan,
        # so the quantifier propagates outward for the nesting check
        p = p[: m.start()] + "X" + m.group(2) + p[m.end():]
    return False


def is_safe(pattern: str) -> bool:
    """Fail-closed safety gate: reject uncompilable or exponential patterns."""
    if not pattern or len(pattern) > MAX_PATTERN_LEN:
        return False
    if pattern.count("(") != pattern.count(")"):
        return False
    if _has_exponential_shape(pattern):
        return False
    try:
        re.compile(pattern)
    except re.error:
        return False
    return True


class _Timeout(Exception):
    pass


def _alarm_handler(signum, frame):  # pragma: no cover - timing dependent
    raise _Timeout()


def safe_fullmatch_all(pattern: str, strings: Sequence[str], budget_s: float = 0.5) -> Optional[List[bool]]:
    """Return ``[fullmatch(pattern, s) for s in strings]``, or ``None`` on
    compile error / unsafe pattern / timeout.

    Layers: ``is_safe`` first (fails closed on exponential shapes). On the main
    thread a SIGALRM timer is armed as defense-in-depth. Off the main thread
    SIGALRM is unavailable, so we *fail closed* on any input longer than
    ``MAX_INPUT_LEN_NO_ALARM`` rather than run an unguarded match."""
    if not is_safe(pattern):
        return None
    try:
        rx = re.compile(pattern)
    except re.error:
        return None

    on_main_thread = threading.current_thread() is threading.main_thread()
    use_alarm = on_main_thread and hasattr(signal, "SIGALRM")
    if not use_alarm:
        # no interruptible guard available: refuse long inputs (is_safe has
        # already removed exponential shapes; this caps polynomial cost too)
        if any(len(s) > MAX_INPUT_LEN_NO_ALARM for s in strings):
            return None
        return [rx.fullmatch(s) is not None for s in strings]

    old = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, budget_s)
    try:
        return [rx.fullmatch(s) is not None for s in strings]
    except _Timeout:  # pragma: no cover - timing dependent
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


# --- Induction ---------------------------------------------------------------

def _char_token(c: str) -> str:
    if c.isdigit():
        return r"\d"
    if c.islower():
        return r"[a-z]"
    if c.isupper():
        return r"[A-Z]"
    return re.escape(c)


def induce_from_example(example: str) -> str:
    """Turn one positive string into a literal-ish template, collapsing runs of
    the same token into a ``+`` quantifier. e.g. 'ab12' -> '[a-z]+\\d+'."""
    tokens = [_char_token(c) for c in example]
    out: List[str] = []
    i = 0
    while i < len(tokens):
        j = i
        while j < len(tokens) and tokens[j] == tokens[i]:
            j += 1
        run = tokens[i]
        if j - i > 1 and run in (r"\d", r"[a-z]", r"[A-Z]"):
            out.append(run + "+")
        else:
            out.extend(tokens[i:j])
        i = j
    return "^" + "".join(out) + "$"


def merge_templates(examples: Sequence[str]) -> str:
    """Induce from several positives and OR them into one alternation, deduped.
    Provides a stronger-than-single-example seed."""
    seen = []
    for ex in examples:
        t = induce_from_example(ex).strip("^$")
        if t not in seen:
            seen.append(t)
    if not seen:
        return "^.*$"
    if len(seen) == 1:
        return "^" + seen[0] + "$"
    return "^(?:" + "|".join(f"(?:{s})" for s in seen) + ")$"


# --- Mutation ----------------------------------------------------------------

# group rule matches balanced parens up to one level of nesting; everything
# evolved here stays within that depth.
_TOKEN_RX = re.compile(
    r"\\.|\[[^\]]*\]|\((?:[^()]|\([^()]*\))*\)|\{[\d,]+\}|[+*?]|\^|\$|."
)


def tokenize(pattern: str) -> List[str]:
    return _TOKEN_RX.findall(pattern)


def _generalize(token: str) -> str:
    order = {r"\d": r"[0-9]", r"[a-z]": r"\w", r"[A-Z]": r"\w", r"\w": r".", }
    return order.get(token, token)


def mutate(pattern: str, rng, hints: Optional[dict] = None) -> str:
    """Apply one guided mutation. ``hints`` (from the Critic) bias the choice:
    {'too_strict': bool, 'too_loose': bool, 'needs_anchor': bool}."""
    hints = hints or {}
    toks = tokenize(pattern)
    if not toks:
        return pattern

    ops = ["generalize", "quantify", "specialize", "anchor", "optional", "duplicate"]
    weights = [1, 1, 1, 1, 1, 1]
    if hints.get("too_strict"):
        weights[ops.index("generalize")] += 3
        weights[ops.index("optional")] += 2
    if hints.get("too_loose"):
        weights[ops.index("specialize")] += 3
        weights[ops.index("anchor")] += 2
    if hints.get("needs_anchor") and "^" not in toks:
        weights[ops.index("anchor")] += 4

    op = rng.choices(ops, weights=weights, k=1)[0]
    idx = rng.randrange(len(toks))

    if op == "generalize":
        toks[idx] = _generalize(toks[idx])
    elif op == "specialize":
        if toks[idx] == ".":
            toks[idx] = r"\w"
        elif toks[idx] == r"\w":
            toks[idx] = rng.choice([r"\d", r"[a-z]"])
    elif op == "quantify":
        if toks[idx] not in "+*?^$" and not toks[idx].startswith("{"):
            toks[idx] = toks[idx] + rng.choice(["+", "*", "{1,3}", "{2,4}"])
    elif op == "optional":
        if toks[idx] not in "+*?^$":
            toks[idx] = toks[idx] + "?"
    elif op == "anchor":
        if "^" not in toks:
            toks.insert(0, "^")
        if "$" not in toks:
            toks.append("$")
    elif op == "duplicate":
        if toks[idx] not in "+*?^$":
            toks.insert(idx, toks[idx])

    candidate = "".join(toks)
    return candidate if is_safe(candidate) else pattern


def _strip_anchors(p: str) -> str:
    if p.startswith("^"):
        p = p[1:]
    if p.endswith("$"):
        p = p[:-1]
    return p


def _split_top_level_alt(s: str) -> List[str]:
    """Split on ``|`` only at paren depth 0, respecting escapes."""
    parts, depth, cur, i = [], 0, [], 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            cur.append(s[i:i + 2])
            i += 2
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        if c == "|" and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    parts.append("".join(cur))
    return parts


def _unwrap_group(body: str) -> str:
    """If ``body`` is exactly one non-capturing group spanning the whole
    string, peel it off (repeatedly). Leaves anything else untouched."""
    while body.startswith("(?:") and body.endswith(")"):
        inner = body[3:-1]
        depth = 0
        balanced = True
        i = 0
        while i < len(inner):
            ch = inner[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    balanced = False
                    break
            i += 1
        if depth != 0 or not balanced:
            break
        body = inner
    return body


def crossover(a: str, b: str, rng) -> str:
    """Splice the head of one pattern with the tail of another (anchored).
    The result is accepted only if it is paren-balanced and safe, so a splice
    through the middle of a group is discarded rather than emitted broken."""
    ta, tb = tokenize(_strip_anchors(a)), tokenize(_strip_anchors(b))
    if not ta or not tb:
        return a
    ca = ta[: rng.randint(1, len(ta))]
    cb = tb[rng.randint(0, len(tb) - 1):]
    candidate = "^" + "".join(ca + cb) + "$"
    if candidate.count("(") != candidate.count(")"):
        return a
    return candidate if is_safe(candidate) else a


def union(a: str, b: str) -> str:
    """OR two (anchored) patterns into one alternation. Each operand is wrapped
    as a whole, non-capturing branch, so its internal groups/alternations are
    preserved exactly — this is how the search *assembles* a multi-branch rule
    from simpler ones on its own, rather than being handed the answer."""
    branches: List[str] = []
    for p in (a, b):
        body = _unwrap_group(_strip_anchors(p))
        for part in _split_top_level_alt(body):
            part = _unwrap_group(part)
            if part and part not in branches:
                branches.append(part)
    if not branches:
        return a
    if len(branches) == 1:
        candidate = "^" + branches[0] + "$"
    else:
        candidate = "^(?:" + "|".join(f"(?:{b_})" for b_ in branches) + ")$"
    return candidate if is_safe(candidate) else a
