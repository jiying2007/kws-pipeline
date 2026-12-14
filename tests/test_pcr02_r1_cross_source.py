from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_cross_source as study


class CrossSourceTests(unittest.TestCase):
    def test_keep_other_peaks_in_sequence(self):
        peaks = [(1, 1462), (3, 2093), (5, 1027), (8, 1462), (9, 2093)]
        self.assertEqual(study.shape(peaks), "XW-XW")
        self.assertEqual(study.shape([]), "")

    def test_paired_uses_same_recording_and_phase(self):
        results = study.paired(["hit", "miss", "miss", "miss", "miss", "hit", "hit", "miss"])
        self.assertEqual(results["direct/room"], {"hit/miss": 1, "miss/hit": 1})
        self.assertEqual(results["room/room_motor"], {"miss/miss": 1, "hit/miss": 1})
        for values in ([], ["hit"]*5):
            with self.assertRaises(ValueError):
                study.paired(values)

    def test_classify_exact_single_not_any_hit(self):
        for label, words, expected in (
            (1, [], "miss"), (0, [], "quiet"), (0, [2], "trigger"),
            (2, [2], "hit"), (1, [1, 1], "duplicate"), (2, [1, 2], "wrong")
        ):
            self.assertEqual(study.outcome(label, words), expected)

    def test_repeated_program_and_callback_time_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            programs = []
            for index in range(3):
                path = Path(folder) / str(index)
                path.write_bytes(bytes([index]))
                programs.append((path, str(index)))
            with self.assertRaises(ValueError):
                study.evaluate(programs[:1]*3, [])
            with patch.object(study.rows.early.clock.audit, "replay", side_effect=[
                    (None, [(1, 640)]), (None, [(1, 1280)]), (None, [])]):
                report = study.evaluate(programs, [(9, 1, "motor", b"ab")])
            self.assertEqual(report["outcomes"]["K1"], {"hit/hit/miss": 1})
            self.assertEqual(report["outcomes"]["source/9/K1"], {"hit/hit/miss": 1})
            self.assertEqual(report["changes"][0][-1], [[(1, 640)], [(1, 1280)], []])

    def test_reject_review_or_source_drift(self):
        with patch.object(study, "reviewed", return_value=[("a", 0, 1, b"ab", "accepted")]*130):
            with self.assertRaises(ValueError):
                study.sources(None)
