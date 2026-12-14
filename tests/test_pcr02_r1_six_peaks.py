import unittest

from tools.codex_assets.pcr02_r1_six_peaks import audit


class SixPeaks(unittest.TestCase):
    def test_delays_and_crossing(self):
        peaks = list(zip([720, 1200, 1680, 2160, 6000, 8880],
                         [1027, 1401, 1462, 2093, 1462, 2093]))
        for start, kind in [(0, "k2"), (720, "cross")]:
            row = audit([(2, start, 5000)], [(1, 720, 2160)], peaks)
            self.assertEqual(row["counts"], {kind: 1, kind+"_within_420": 1, kind+"_within_480": 1})
            self.assertTrue(row["details"][0]["in_target"])
            self.assertEqual(row["details"][0]["second_ms"], 420)
        # The scorer must still see peaks beyond the annotated target.
        row = audit([(1, 0, 2400), (2, 2800, 9000)], [(1, 720, 2160)], peaks)
        self.assertFalse(row["details"][0]["in_target"])
        self.assertEqual(row["counts"]["k1_within_420"], 1)

    def test_no_invented_suffix(self):
        peaks = list(zip([720, 1200, 1680, 2160, 6000, 8880],
                         [1027, 1401, 1932, 2093, 1462, 2093]))
        row = audit([(2, 0, 9000)], [(1, 720, 2160)], peaks)
        self.assertEqual(row["counts"], {"k2": 1})
        self.assertIsNone(row["details"][0]["second_ms"])
        with self.assertRaises(ValueError):
            audit([(2, 0, 9000)], [], peaks[::-1])
