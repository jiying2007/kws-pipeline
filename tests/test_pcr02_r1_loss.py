"""Contract tests for three-way pre-commit loss scoring."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_loss as loss


class GapScoring(unittest.TestCase):
    def test_gain_and_loss_are_distinct(self):
        def observe(_, pcm, position):
            good, bad = (1, 0), (0, 0)
            return {0: [good] * 3, 5: [good, bad, bad], 6: [bad, bad, good]}[position]
        with patch.object(loss, "outcomes", observe):
            row = loss.score_stress(None, [("positive", 1, b"", [5, 6])])["positive"]
        self.assertEqual((row["seq_only_correct"], row["padded_correct"]), (1, 1))
        self.assertEqual((row["padded_gain"], row["padded_loss"]), (1, 1))

    def test_wrong_or_multiple_never_scores_as_hit(self):
        def observe(_, pcm, position):
            return [(2, 0), (0, 1), (1, 1)] if position else [(1, 0)] * 3
        with patch.object(loss, "outcomes", observe):
            row = loss.score_stress(None, [("positive", 1, b"", [6])])["positive"]
        for policy in loss.POLICIES:
            self.assertEqual(row[policy + "_correct"], 0)
            self.assertEqual(row[policy + "_wrong_or_multiple"], 1)

    def test_require_injection_and_actual_frame_count(self):
        for stats in (b"frames=5 lost=1 gaps=1", b"frames=6 lost=0 gaps=1", b"frames=6 lost=1 gaps=0"):
            output = stats + b" seq_only=0,0 guarded=0,0 padded=0,0"
            with patch.object(loss.subprocess, "run", return_value=SimpleNamespace(stdout=output)):
                with self.assertRaises(ValueError):
                    loss.outcomes(Path("test"), bytes(1280 * 6), 5)

    def test_adjacent_negative_pairs_do_not_enter_positive_set(self):
        with patch.object(loss, "development_clips", return_value=[
                (0, bytes(12801 + 1)), (1, bytes(12800)), (0, bytes(15360))]):
            cases = list(loss.stress_cases(None))
        self.assertEqual([row[0] for row in cases], ["negative", "positive", "negative", "join", "join"])
        self.assertEqual([row[-1] for row in cases[-2:]], [[11, 12], [12, 13]])
        self.assertTrue(all(len(row[2]) % 1280 == 0 for row in cases))
