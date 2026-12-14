"""Offline grouping and transform guards, no external engine required."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from tools.codex_assets import pcr02_r1_tempo as tempo


class Tempo(unittest.TestCase):
    def test_grouped_phases(self):
        rows = [["hit", "miss", "hit"], ["negative_clear", "negative_trigger", "negative_trigger"],
                ["miss", "wrong_or_multiple", "hit"]]
        report = tempo.summarize([2, 0, 1], rows)
        self.assertEqual(report["counts"], {"k2": 2, "k1": 1, "wrong": 1, "false_clips": 2})
        self.assertEqual(report["positives"], [2, 1])
        self.assertEqual(report["negative_indices"], [1])
        with self.assertRaises(ValueError):
            tempo.summarize([1], [[]])

    def test_unity_is_distinct_from_unfiltered(self):
        with patch.object(tempo.subprocess, "run", return_value=SimpleNamespace(stdout=b"bb")) as run:
            self.assertEqual(tempo.transform(b"aa", None, "test"), b"aa")
            run.assert_not_called()
            self.assertEqual(tempo.transform(b"aa", 100, "test"), b"bb")
            self.assertIn("atempo=1.00", run.call_args.args[0])

    def test_bad_tempo_or_output(self):
        with self.assertRaises(ValueError):
            tempo.transform(bytes(16000), 0, "test")
        for invalid in (b"", bytes(16001), bytes(30000)):
            with patch.object(tempo.subprocess, "run", return_value=SimpleNamespace(stdout=invalid)):
                with self.assertRaises(ValueError):
                    tempo.transform(bytes(16000), 100, "test")
