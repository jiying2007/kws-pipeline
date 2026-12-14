"""Paired scoring and CTC peak diagnostics."""
import unittest

from tools.codex_assets.pcr02_r1_duplicate import classify_pair, trace


class Duplicate(unittest.TestCase):
    def test_positive_exactly_once(self):
        self.assertEqual(classify_pair(2, [], [2])["gained"], 1)
        for changed in ([1], [2, 2], [1, 2], []):
            row = classify_pair(2, [2], changed)
            self.assertEqual(row["lost"], 1)
            self.assertEqual(row["candidate_wrong_or_multiple"], int(bool(changed)))

    def test_negative_counts_and_event_changes(self):
        self.assertEqual(classify_pair(0, [], [2])["added"], 1)
        self.assertEqual(classify_pair(None, [1], [])["removed"], 1)
        row = classify_pair(None, [1], [1, 2])
        self.assertEqual(row["added"], 0)
        self.assertEqual(row["extra_events"], 1)

    def test_ctc_blank_and_duplicate(self):
        blank = {0: 1, 1462: -2, 2093: 1}
        wo = {0: 0, 1462: -2, 2093: 1}
        rows = trace([wo, wo, blank, blank, blank, blank, wo], 2)
        self.assertEqual([row["frame"] for row in rows], [0, 6])
        self.assertEqual(rows[1]["deficits"], {"1462": 3})
        self.assertEqual(rows[1]["above_blank"], 1)
