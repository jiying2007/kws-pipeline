import subprocess
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_long_gap as gap


class LongGap(unittest.TestCase):
    def test_retry_pair(self):
        trace = b"MAIN 59 3\nMAIN 76 4\nMAIN 114 3\n"
        old = subprocess.CompletedProcess([], 0, b"END 97920 203 0 0 0 0 0 0 108968\n", trace)
        new = subprocess.CompletedProcess([], 0, (
            b"RETRY 70320 70400 1 2 24720 1 16.0 0.9\n"
            b"END 97920 203 0 1 0 1 1 0 108968\n"), trace + b"FAST 19 3\n")
        job = (73, 2, 90, 0, bytes(81920*2))
        with patch.object(gap.subprocess, "run", side_effect=[old, new]) as run:
            key, stats, change = gap.compare(["probe"], job)
            self.assertEqual(key, (73, 90, 0))
            self.assertEqual(change, ([], [2]))
            self.assertEqual(stats["correct_after"], 1)
            self.assertNotIn("--long-gap", run.call_args_list[0].args[0])
            self.assertIn("--long-gap", run.call_args_list[1].args[0])
        with patch.object(gap.subprocess, "run", side_effect=[old, new]) as run:
            gap.compare(["probe"], job, gap23=True)
            baseline, candidate = [c.args[0] for c in run.call_args_list]
            self.assertIn("--long-gap", baseline)
            self.assertNotIn("--retry-gap23", baseline)
            self.assertEqual(candidate, baseline + ["--retry-gap23"])
        with patch.object(gap.subprocess, "run", side_effect=[old, new]) as run:
            gap.compare(["probe"], job, gap23=True, weak=True)
            baseline, candidate = [c.args[0] for c in run.call_args_list]
            self.assertIn("--long-gap", baseline)
            self.assertIn("--retry-gap23", baseline)
            self.assertNotIn("--weak-wo", baseline)
            self.assertEqual(candidate, baseline + ["--weak-wo"])
        with patch.object(gap.subprocess, "run", side_effect=[old, new]) as run:
            gap.compare(["probe"], job, gap23=True, weak=True, paired=True)
            baseline, candidate = [c.args[0] for c in run.call_args_list]
            self.assertEqual(baseline[-3:], ["--long-gap", "--retry-gap23", "--weak-wo"])
            self.assertEqual(candidate, baseline + ["--paired-slow"])
        new.stderr = trace.replace(b"76", b"77")
        with patch.object(gap.subprocess, "run", side_effect=[old, new]), self.assertRaises(ValueError):
            gap.compare(["probe"], job)

    def test_failed_retry_and_no_trigger(self):
        for attempts, reason in ((0, "no_retry"), (1, "retry_rejected")):
            with patch.object(gap, "score", return_value=([], [], [], attempts)):
                _, stats, change = gap.compare(["probe"], (73, 2, 90, 10, bytes(32)))
                self.assertEqual(stats[reason], 1)
                self.assertIsNone(change)
