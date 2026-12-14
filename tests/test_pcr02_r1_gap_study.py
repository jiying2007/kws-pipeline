import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_gap_study as gap
from tools.codex_assets import pcr02_r1_long_pair as pair


class GapStudyTests(unittest.TestCase):
    def test_erasure_filters_duration_and_shifts_by_samples(self):
        rows = [(("development64", 35), 60, 120, ms, b"ab") for ms in (0, 10, 20)]
        with patch.object(pair.alignment, "inputs", return_value=rows):
            cases = list(pair.shortened(None))
        self.assertEqual([c[1] for c in cases], list(range(480)))
        self.assertEqual(cases[-1][3], bytes(958) + cases[0][3])

    def test_first_cut_grid_is_dense_only_for_historical_source(self):
        rows = [(("development64", i), 60, 120, 0, b"ab") for i in (34, 35)]
        with patch.object(pair.alignment, "inputs", return_value=rows):
            cases = list(pair.first_cuts(None))
        self.assertEqual([c[1][-1] for c in cases], list(range(0, 30, 5)) + list(range(30)))
        self.assertEqual(len(cases[1][3]) - len(cases[0][3]), 5 * 32)

    def test_repeated_suffix_must_be_shorter_than_prefix(self):
        pcm = bytes(32 * 800)
        with patch.object(gap.cross, "sources", return_value=[(6, 2, pcm)]), patch.object(
                pair.inner, "quiet_cut", return_value=32 * 360):
            cases = list(pair.cross_cuts(None))
        self.assertEqual(len(cases), 24)
        self.assertEqual({row[0] for row in cases}, {"repeat240"})
        self.assertEqual(len({row[1] for row in cases}), 24)

    def test_competing_scores_and_timing(self):
        frames = [{0: 10., gap.X: 1., gap.W: 2., 100: 0.} for _ in range(25)]
        frames[15][gap.X] = 8.
        frames[15][100] = 5.
        frames[16][100] = 11.
        frames[22][gap.W] = 13.
        peaks = [(0, gap.X), (8, gap.W), (22, gap.W)]
        row, = gap.evidence(frames, peaks)
        self.assertEqual(row["shape"], "XWW")
        self.assertEqual(row["terminal"], 3.)
        self.assertEqual(min(row["choices"]), (2., 15, -7, 7, -3.))
        self.assertNotIn(16, [item[1] for item in row["choices"]])

    def test_missing_first_wo_and_intervening_rival(self):
        frames = [{0: 10., gap.X: 0., gap.W: 7.} for _ in range(15)]
        peaks = [(0, gap.X), (8, gap.X), (14, gap.W)]
        row, = gap.evidence(frames, peaks)
        self.assertEqual(row["shape"], "XXW")
        self.assertEqual(row["choices"][3], (3., 4, 4, 10, -7.))
        self.assertEqual(list(gap.evidence(frames, [peaks[0], (4, 111), *peaks[1:]])), [])
