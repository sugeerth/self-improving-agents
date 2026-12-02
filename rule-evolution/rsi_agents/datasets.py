"""Synthetic-but-realistic labeled tasks for rule synthesis.

Each task has a *hidden* ground-truth regex used only to generate labels and
hard negatives. The synthesizer never sees it — it only sees labeled strings
and must recover a rule that generalizes to a held-out split.

Returning labeled (string, bool) pairs keeps the fitness metric honest: F1 is
measured against ground truth on strings the search never trained on.
"""

from __future__ import annotations

import random
import re
import zlib
from dataclasses import dataclass, field
from typing import Callable, List, Tuple


@dataclass
class Task:
    name: str
    description: str
    # ground-truth membership oracle (used ONLY to label data)
    oracle: Callable[[str], bool]
    positives: List[str] = field(default_factory=list)
    # "hard" negatives that look superficially similar to positives
    hard_negatives: List[str] = field(default_factory=list)


def _digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(n))


def _letters(rng: random.Random, n: int, alphabet: str = "abcdefghijklmnopqrstuvwxyz") -> str:
    return "".join(rng.choice(alphabet) for _ in range(n))


# --- Generators: each returns (positive_examples, hard_negatives) ------------

def _gen_email(rng: random.Random, n: int) -> Tuple[List[str], List[str]]:
    tlds = ["com", "org", "io", "net", "edu", "co"]
    pos, neg = [], []
    for _ in range(n):
        user = _letters(rng, rng.randint(3, 9)) + (("." + _letters(rng, rng.randint(1, 4))) if rng.random() < 0.4 else "")
        dom = _letters(rng, rng.randint(3, 8))
        pos.append(f"{user}@{dom}.{rng.choice(tlds)}")
    for _ in range(n):
        kind = rng.randint(0, 3)
        if kind == 0:  # missing @
            neg.append(f"{_letters(rng, 5)}{_letters(rng, 4)}.com")
        elif kind == 1:  # missing tld
            neg.append(f"{_letters(rng, 5)}@{_letters(rng, 4)}")
        elif kind == 2:  # double @
            neg.append(f"{_letters(rng, 4)}@@{_letters(rng, 4)}.com")
        else:  # space inside
            neg.append(f"{_letters(rng, 4)} @{_letters(rng, 4)}.com")
    return pos, neg


def _gen_phone(rng: random.Random, n: int) -> Tuple[List[str], List[str]]:
    pos, neg = [], []
    for _ in range(n):
        a, b, c = _digits(rng, 3), _digits(rng, 3), _digits(rng, 4)
        sep = rng.choice(["-", ".", " "])
        paren = rng.random() < 0.5
        pos.append(f"({a}) {b}{sep}{c}" if paren else f"{a}{sep}{b}{sep}{c}")
    for _ in range(n):
        kind = rng.randint(0, 2)
        if kind == 0:  # too few digits
            neg.append(f"{_digits(rng, 3)}-{_digits(rng, 2)}")
        elif kind == 1:  # letters mixed in
            neg.append(f"{_digits(rng, 3)}-{_letters(rng, 3)}-{_digits(rng, 4)}")
        else:  # too many digits
            neg.append(_digits(rng, 12))
    return pos, neg


def _gen_ipv4(rng: random.Random, n: int) -> Tuple[List[str], List[str]]:
    pos, neg = [], []
    for _ in range(n):
        pos.append(".".join(str(rng.randint(0, 255)) for _ in range(4)))
    for _ in range(n):
        kind = rng.randint(0, 2)
        if kind == 0:  # octet out of range
            neg.append(".".join(str(rng.randint(256, 999)) for _ in range(4)))
        elif kind == 1:  # wrong group count
            neg.append(".".join(str(rng.randint(0, 255)) for _ in range(rng.choice([3, 5]))))
        else:  # letters
            neg.append(".".join(_letters(rng, 2) for _ in range(4)))
    return pos, neg


def _gen_hexcolor(rng: random.Random, n: int) -> Tuple[List[str], List[str]]:
    pos, neg = [], []
    for _ in range(n):
        length = rng.choice([3, 6])
        pos.append("#" + "".join(rng.choice("0123456789abcdef") for _ in range(length)))
    for _ in range(n):
        kind = rng.randint(0, 2)
        if kind == 0:  # missing hash
            neg.append("".join(rng.choice("0123456789abcdef") for _ in range(6)))
        elif kind == 1:  # bad length
            neg.append("#" + "".join(rng.choice("0123456789abcdef") for _ in range(rng.choice([4, 5, 7]))))
        else:  # non-hex letter
            neg.append("#" + _letters(rng, 6, "ghijklmnopqrstuvwxyz"))
    return pos, neg


def _gen_isodate(rng: random.Random, n: int) -> Tuple[List[str], List[str]]:
    pos, neg = [], []
    for _ in range(n):
        y = rng.randint(1900, 2099)
        m = rng.randint(1, 12)
        d = rng.randint(1, 28)
        pos.append(f"{y:04d}-{m:02d}-{d:02d}")
    for _ in range(n):
        kind = rng.randint(0, 2)
        if kind == 0:  # US format
            neg.append(f"{rng.randint(1,12):02d}/{rng.randint(1,28):02d}/{rng.randint(1900,2099)}")
        elif kind == 1:  # bad month
            neg.append(f"{rng.randint(1900,2099):04d}-{rng.randint(13,19):02d}-{rng.randint(1,28):02d}")
        else:  # missing separators
            neg.append(_digits(rng, 8))
    return pos, neg


_ORACLES = {
    "email": re.compile(r"[a-z]+(\.[a-z]+)?@[a-z]+\.[a-z]{2,3}\Z"),
    "phone": re.compile(r"(\(\d{3}\) \d{3}[-. ]\d{4}|\d{3}[-. ]\d{3}[-. ]\d{4})\Z"),
    "ipv4": None,  # special-cased below (range check)
    "hexcolor": re.compile(r"#([0-9a-f]{3}|[0-9a-f]{6})\Z"),
    "isodate": None,  # special-cased below (month range check)
}


def _ipv4_oracle(s: str) -> bool:
    parts = s.split(".")
    if len(parts) != 4:
        return False
    for p in parts:
        if not p.isdigit() or not (0 <= int(p) <= 255):
            return False
        if len(p) > 1 and p[0] == "0":
            return False
    return True


def _isodate_oracle(s: str) -> bool:
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", s)
    if not m:
        return False
    _, mo, d = m.groups()
    return 1 <= int(mo) <= 12 and 1 <= int(d) <= 31


def _make_oracle(name: str) -> Callable[[str], bool]:
    if name == "ipv4":
        return _ipv4_oracle
    if name == "isodate":
        return _isodate_oracle
    pat = _ORACLES[name]
    return lambda s: pat.fullmatch(s) is not None


_GENERATORS = {
    "email": _gen_email,
    "phone": _gen_phone,
    "ipv4": _gen_ipv4,
    "hexcolor": _gen_hexcolor,
    "isodate": _gen_isodate,
}

TASKS = {
    "email": "Valid lowercase email addresses",
    "phone": "US phone numbers (several separator styles)",
    "ipv4": "IPv4 addresses with octets in 0-255",
    "hexcolor": "CSS hex colors (#rgb or #rrggbb)",
    "isodate": "ISO-8601 calendar dates (YYYY-MM-DD)",
}


def make_task(name: str, n_per_class: int = 120, seed: int = 0) -> Task:
    """Build a fully labeled task. Deterministic given (name, n, seed)."""
    if name not in _GENERATORS:
        raise KeyError(f"unknown task {name!r}; choices: {sorted(_GENERATORS)}")
    # stable across processes (Python's str hash is salted by PYTHONHASHSEED)
    rng = random.Random(zlib.crc32(name.encode()) ^ seed)
    oracle = _make_oracle(name)
    pos, neg = _GENERATORS[name](rng, n_per_class)
    # sanity: every generated positive must satisfy the oracle, every hard
    # negative must violate it — otherwise the labels would be wrong.
    pos = [p for p in pos if oracle(p)]
    neg = [g for g in neg if not oracle(g)]
    return Task(name=name, description=TASKS[name], oracle=oracle, positives=pos, hard_negatives=neg)
