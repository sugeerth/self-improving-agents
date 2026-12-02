"""Optional Claude backend for the Proposer/Critic agents.

The whole system runs deterministically offline with no API key. If
ANTHROPIC_API_KEY is set *and* the ``anthropic`` SDK is installed, agents may
ask Claude to propose candidate regexes from the labeled examples. Any failure
(no key, no SDK, network error, bad output) silently falls back to the local
operators, so the run never depends on the network.
"""

from __future__ import annotations

import json
import os
import re
from typing import List, Optional, Sequence

# Cheap, fast model is plenty for proposing short regexes.
_MODEL = "claude-haiku-4-5-20251001"


def claude_available() -> bool:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
    except Exception:
        return False
    return True


def propose_regexes(
    positives: Sequence[str],
    negatives: Sequence[str],
    current_best: Optional[str],
    n: int = 4,
) -> List[str]:
    """Ask Claude for candidate regexes. Returns [] on any problem so callers
    can fall back to local induction/mutation."""
    if not claude_available():
        return []
    try:
        import anthropic

        client = anthropic.Anthropic()
        pos = list(positives)[:20]
        neg = list(negatives)[:20]
        prompt = (
            "You are a regex synthesis agent. Propose Python `re.fullmatch` "
            "patterns that match ALL the POSITIVE strings and NONE of the "
            "NEGATIVE strings. Prefer simple, anchored patterns.\n\n"
            f"POSITIVE:\n{json.dumps(pos)}\n\n"
            f"NEGATIVE:\n{json.dumps(neg)}\n\n"
            f"Current best (may be weak): {current_best!r}\n\n"
            f"Return ONLY a JSON array of up to {n} distinct regex strings."
        )
        msg = client.messages.create(
            model=_MODEL,
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(block.text for block in msg.content if block.type == "text")
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if not match:
            return []
        out = json.loads(match.group(0))
        return [s for s in out if isinstance(s, str)][:n]
    except Exception:
        return []
