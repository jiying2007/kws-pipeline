import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_onset as onset


class OnsetTest(unittest.TestCase):
    def test_factorial_prefix_and_onset_are_independent(self):
        left = b"xy"*2400
        lead = b"\x02\x00"*480
        right = lead+b"ab"*6400
        intact, zero = list(onset.matched(left, right))
        self.assertEqual((intact[0], zero[0]), ("intact", "zero"))
        for j in (1, 2):
            self.assertTrue(intact[j].endswith(right+bytes(16000)))
            self.assertTrue(zero[j].endswith(bytes(640)+right[640:]+bytes(16000)))
        self.assertEqual(intact[1].replace(left, bytes(len(left))), intact[2])
        self.assertEqual(zero[1].replace(left, bytes(len(left))), zero[2])

    def test_preservation_guard_detects_zeroed_lead(self):
        left = b"xy"*2400
        right = b"\x02\x00"*480+b"ab"*6400
        bad = list(onset.join.variants(left, right, True))
        with patch.object(onset.join, "variants", return_value=bad):
            with self.assertRaisesRegex(ValueError, "target"):
                list(onset.matched(left, right))

    def test_phase_clock_and_length(self):
        clip = b"\x01\x00"*480+b"ab"*6400
        with patch.object(onset.pair, "inputs", return_value={"id": (2, clip)}):
            rows = list(onset.jobs(None, True))
        self.assertEqual(len(rows), 60)
        for name, ms, a, b in rows:
            n = (int(name.split("/")[1])+ms)*32
            self.assertEqual(a[n-640:], clip+bytes(16000))
            self.assertEqual(b[n:], a[n:])
            self.assertFalse(any(b[:n]))
            self.assertEqual(len(a), len(b))

    def test_paired_counts_not_net_difference(self):
        cases = {b"a": [(2, 0, 10, 11)], b"b": [], b"c": [(1, 0, 10, 11)]}
        jobs = [("x", i, a, b) for i, (a,b) in enumerate(((b"a", b"b"), (b"b", b"a"), (b"a", b"c")))]
        with patch.object(onset.join.tail, "decode", side_effect=lambda path, pcm: cases[pcm]):
            result = onset.evaluate(None, jobs, False)
        counts = result["totals"]["x"]
        self.assertEqual((counts["lost"], counts["gained"], counts["other"]), (2, 1, 1))
        self.assertEqual(result["misses"]["x"], [1])
