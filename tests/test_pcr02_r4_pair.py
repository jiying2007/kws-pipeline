"""R1/R4 same-PCM comparison accounting."""
import unittest
from tools.codex_assets import pcr02_r4_pair as pair


class PairTests(unittest.TestCase):
    def test_no_double_credit(self):
        lost = pair.paired(1, [1], [1, 1])
        self.assertEqual((lost["k1"], lost["lost"], lost["wrong_or_multiple"]), (0, 1, 1))
        self.assertEqual(pair.paired(2, [1], [2])["gained"], 1)
        counts = pair.paired(0, [], [2, 1])
        self.assertEqual((counts["triggered"], counts["negative_events"], counts["new_trigger"]), (1, 2, 1))

    def test_join_window(self):
        ends = [16000, 32000]
        counts = pair.negative_counts(ends, [(16000, 1), (16001, 2), (24000, 1), (24001, 2)])
        self.assertEqual(dict(counts), dict(k1=2, k2=2, events=4, near_join=2))
        for bad in [(0, 1), (32001, 1), (1, 0)]:
            with self.assertRaises(ValueError):
                pair.negative_counts(ends, [bad])

    def test_incomplete_input(self):
        bridge = pair.Bridge.__new__(pair.Bridge)
        for size in (0, 798, 801):
            with self.assertRaises(ValueError):
                bridge.features(bytes(size))
