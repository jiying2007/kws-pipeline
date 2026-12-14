import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_repeat_tail as study


class RepeatTail(unittest.TestCase):
    def test_continuous_alignment_and_limits(self):
        rows = [[1, 0, 0, 0, 0, 0] for _ in range(100)]
        for frame, label in ((1, 5), (18, 3), (19, 3), (30, 4), (53, 3)):
            rows[frame][label] = 2
        self.assertEqual(list(study.triples(rows)), [(18, 30, 53)])
        start, stop = 720 + 480*18, 720 + 480*67
        marks = [(2, start, stop), (1, 0, stop), (2, start-1, stop-4800)]
        with patch.object(study, "anchored_score", return_value=.95) as score:
            count, hits = study.scan(b"", rows, marks, (.95, -1))
            score.assert_called_once_with(b"", (24, 59))
        self.assertEqual(count, 1)
        self.assertEqual(hits[0]["targets"], [2])
        self.assertTrue(hits[0]["joint"])
        rows[52][3] = 2
        self.assertEqual(study.scan(b"", rows, marks, (.95, -1)), (1, []))

    def test_missing_anchor_stays_in_denominator(self):
        result = study.report([None, (.9, -1), (.8, 1), (.95, -2)], (.9, -1))
        self.assertEqual((result["trials"], result["anchored"]), (4, 3))
        self.assertEqual((result["similarity"], result["joint"]), (2, 1))
        self.assertEqual(study.report([None], (.9, -1))["ranges"], [])

    def test_terminal_must_beat_competitors_on_same_frame(self):
        rows = [[1, 0, 0, 0, 0, 0] for _ in range(60)]
        for frame, label in ((12, 3), (22, 4), (40, 3)):
            rows[frame][label] = 2
        rows[48] = [5, 0, 0, 0, 3, 0]
        rows[49] = [0, 0, 0, 0, 3, 6]
        rows[53] = [0, 0, 0, 0, 10, 0]
        with patch.object(study, "anchored_score", return_value=.95) as score:
            self.assertEqual(study.evidence(b"", rows), (.95, -1))
            score.assert_called_once_with(b"", (16, 44))
        with self.assertRaises(ValueError):
            study.evidence(b"", rows[:52])

    def test_invalid_trace(self):
        self.assertIsNone(study.evidence(b"", [[1, 0, 0, 0, 0, 0]]))
        for trace in ([], [[1]], [[float("nan")] * 6]):
            with self.assertRaises(ValueError):
                study.evidence(b"", trace)
