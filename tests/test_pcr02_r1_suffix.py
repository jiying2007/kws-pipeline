import unittest

from tools.codex_assets.pcr02_r1_suffix import outcome


class RejectedSuffix(unittest.TestCase):
    def test_cut_is_last_prefix_sample(self):
        def score(first, last, label=2):
            return outcome([(2, first, last, 300)], label, 100, 250)
        self.assertEqual(score(50, 100), "prefix")
        self.assertEqual(score(100, 150), "cross")
        self.assertEqual(score(101, 150), "local")
        self.assertEqual(score(250, 280), "local")
        self.assertEqual(score(251, 280), "tail")
        self.assertEqual(score(101, 180, 0), "negative")
        self.assertEqual(score(101, 180, 1), "wrong")
        with self.assertRaises(ValueError):
            score(180, 150)

    def test_zero_or_multiple(self):
        self.assertEqual(outcome([], 1, 100, 250), "miss")
        self.assertEqual(outcome([], 0, 100, 250), "clear")
        rows = [(2, 60, 120, 125), (2, 150, 220, 225)]
        self.assertEqual(outcome(rows, 2, 100, 250), "multiple")
