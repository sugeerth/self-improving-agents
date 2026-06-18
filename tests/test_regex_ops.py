import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import random
import unittest

from rsi_agents import regex_ops as R


class TestRegexOps(unittest.TestCase):
    def test_is_safe_rejects_nested_quantifier(self):
        self.assertFalse(R.is_safe(r"(a+)+"))
        self.assertFalse(R.is_safe(r"(\d*)*"))
        self.assertFalse(R.is_safe(r"(?:a+)+"))
        self.assertFalse(R.is_safe(r"(a(b)+c)+"))  # nested through groups
        self.assertTrue(R.is_safe(r"^\d+$"))

    def test_is_safe_fails_closed_on_redos(self):
        # the shapes the first reviewer's verifier confirmed
        self.assertFalse(R.is_safe(r"(a|a)+"))       # overlapping alternation
        self.assertFalse(R.is_safe(r"(.*a){10}"))    # quantified group w/ quant
        self.assertFalse(R.is_safe(r"(?:\w|\w)+"))

    def test_is_safe_rejects_uncompilable(self):
        self.assertFalse(R.is_safe(r"(unclosed"))
        self.assertFalse(R.is_safe(r"a)b"))  # unbalanced parens

    def test_induce_collapses_runs(self):
        # 'ab12' -> letters run + digit run
        self.assertEqual(R.induce_from_example("ab12"), r"^[a-z]+\d+$")

    def test_safe_fullmatch_all_basic(self):
        res = R.safe_fullmatch_all(r"\d+", ["123", "abc", "4"])
        self.assertEqual(res, [True, False, True])

    def test_safe_fullmatch_all_bad_pattern_returns_none(self):
        self.assertIsNone(R.safe_fullmatch_all(r"(bad", ["x"]))

    def test_union_builds_alternation(self):
        u = R.union(r"^\d+$", r"^[a-z]+$")
        self.assertTrue(R.is_safe(u))
        res = R.safe_fullmatch_all(u, ["123", "abc", "1a"])
        self.assertEqual(res, [True, True, False])

    def test_union_preserves_internal_groups(self):
        # regression: naive split('|') used to shred operands with groups.
        # union of {ac,bc} and {ad,bd} must accept all four, none else.
        u = R.union(r"^(?:a|b)c$", r"^(?:a|b)d$")
        self.assertTrue(R.is_safe(u), u)
        res = R.safe_fullmatch_all(u, ["ac", "bc", "ad", "bd", "cc", "a"])
        self.assertEqual(res, [True, True, True, True, False, False])

    def test_union_flattens_and_dedups(self):
        u = R.union(r"^(?:x|y)$", r"^(?:y|z)$")
        # four nominal branches collapse to x|y|z
        self.assertEqual(u.count("|"), 2)
        res = R.safe_fullmatch_all(u, ["x", "y", "z", "w"])
        self.assertEqual(res, [True, True, True, False])

    def test_crossover_is_balanced_and_safe(self):
        rng = random.Random(0)
        for _ in range(300):
            c = R.crossover(r"^(?:a|b)c$", r"^d(?:e|f)$", rng)
            self.assertEqual(c.count("("), c.count(")"), c)
            self.assertTrue(R.is_safe(c), c)

    def test_tokenize_handles_nested_group(self):
        toks = R.tokenize(r"a(b(c)d)e")
        self.assertIn(r"(b(c)d)", toks)

    def test_mutate_stays_safe(self):
        rng = random.Random(0)
        p = r"^\d+$"
        for _ in range(200):
            p = R.mutate(p, rng, {"too_loose": True})
            self.assertTrue(R.is_safe(p), p)


if __name__ == "__main__":
    unittest.main()
