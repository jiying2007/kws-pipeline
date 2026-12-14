"""Synthetic protocol tests only. No vendor engine or audio access."""
import json
import unittest
from unittest.mock import Mock, patch

from tools.codex_assets import pcr02_qivw_pair as pair


class ReferenceProtocol(unittest.TestCase):
    def setUp(self):
        self.cases = {"a" * 64: (1, bytes(640)), "b" * 64: (0, bytes(1280))}
        self.rows = [dict(pair.identity(k, pcm), completed=True, slots=[1, 0] if label else [])
                     for k, (label, pcm) in self.cases.items()]

    def read(self, rows):
        return pair.read_vendor(map(json.dumps, rows), self.cases)

    def test_slot_order_and_silence(self):
        self.assertEqual(self.read(self.rows[::-1]), {"a" * 64: [1, 2], "b" * 64: []})

    def test_label_breakdown(self):
        cases = {"a": (1, b"a"), "b": (0, b"b"), "c": (2, b"c")}
        program = Mock()
        program.read_bytes.return_value = b"test"
        with patch.object(pair, "replay", side_effect=[[1], [], []] * 2):
            solo = pair.evaluate(program, cases)
            paired = pair.evaluate(program, cases, {"a": [], "b": [1], "c": [2]})
        self.assertFalse(solo["vendor_comparison"])
        self.assertTrue(all(not g["pairs"] for g in solo["by_label"]))
        self.assertEqual(paired["r1"], {"hit": 1, "negative_clear": 1, "miss": 1})
        self.assertEqual([g["label"] for g in paired["by_label"]], [0, 1, 2])
        self.assertEqual(paired["by_label"][2]["pairs"], [dict(qivw="hit", r1="miss", count=1)])
        self.assertEqual(paired["by_label"][1]["pairs"], [dict(qivw="miss", r1="hit", count=1)])

    def test_replay_changed(self):
        program = Mock()
        program.read_bytes.side_effect = [b"before", b"after"]
        with patch.object(pair, "replay", return_value=[]), self.assertRaisesRegex(ValueError, "Replay changed"):
            pair.evaluate(program, self.cases)

    def test_no_missing_or_duplicated_clips(self):
        for rows in (self.rows[:1], self.rows * 2, []):
            with self.assertRaises(ValueError):
                self.read(rows)

    def test_reject_incompatible_records(self):
        for field, invalid in (("samples", 1), ("samples", 320.0), ("protocol", "other"),
                               ("resource_sha256", "other"), ("library_sha256", "other"),
                               ("pcm_sha256", "other"), ("slots", [True]), ("slots", [2]),
                               ("completed", 1), ("completed", False), ("raw", "data")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.read([dict(self.rows[0], **{field: invalid}), self.rows[1]])

    def test_duplicate_json_key(self):
        with self.assertRaises(ValueError):
            pair.read_vendor(['{"slots":[],"slots":[1]}'], {})

    def test_outcomes(self):
        self.assertEqual(pair.classify(1, [1]), "hit")
        self.assertEqual(pair.classify(1, [1, 1]), "wrong_or_multiple")
        self.assertEqual(pair.classify(2, [1]), "wrong_or_multiple")
        self.assertEqual(pair.classify(1, []), "miss")
        self.assertEqual(pair.classify(0, []), "negative_clear")
        self.assertEqual(pair.classify(0, [2]), "negative_trigger")
