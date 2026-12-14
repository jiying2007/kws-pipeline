"""Regression checks for paired development-only scene comparisons."""
import struct
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_scenes as scenes


class SceneTests(unittest.TestCase):
    def test_highpass(self):
        pcm = struct.pack("<4h", 1600, 1600, 1600, 1600)
        self.assertEqual(struct.unpack("<4h", scenes.highpass(pcm)), (1600, 1500, 1406, 1318))
        self.assertEqual(scenes.highpass(bytes(40)), bytes(40))
        for sign in (-1, 1):
            x = struct.pack("<2h", -32767 * sign, 32767 * sign)
            self.assertEqual(struct.unpack("<2h", scenes.highpass(x))[1],
                             32767 if sign == 1 else -32768)
        with self.assertRaises(ValueError):
            scenes.highpass(b"x")

    def test_strict_hit_and_negative(self):
        counts = scenes.score(1, [1], [1, 1])
        self.assertEqual((counts["lost"], counts["wrong_or_multiple"]), (1, 1))
        self.assertEqual(scenes.score(2, [1], [2])["gained"], 1)
        self.assertEqual(scenes.score(0, [], [1, 2])["negative_triggers"], 1)

    def test_phase_covers_full_stride(self):
        clean = {"p": (1, b"AB"), "n": (0, b"CD")}
        def fake_replay(_, data):
            self.assertTrue(data.endswith(bytes(8000)))
            return [1] if len(data) == 629 * 32 + 4 + 8000 else []
        with patch.object(scenes, "replay", side_effect=fake_replay) as replay:
            rows = scenes.phase_probe(Path("unused"), clean, {"n": b"EFGH", "p": b"IJKL"})
        self.assertEqual(replay.call_count, 120)
        self.assertEqual([(row["word"], row["control"], row["scene"]) for row in rows],
                         [(1, 1, 1), (0, 1, 1)])

    def test_phase_pairs_do_not_hide_swapped_offsets(self):
        def run(exe, data):
            offset = (len(data) - 8002) // 32 - 600
            return [1] if offset == int(exe) else []
        with patch.object(scenes, "replay", side_effect=run):
            rows = scenes.phase_probe("29", {"a": (1, b"ab"), "b": (0, b"cd")},
                                      {"a": b"ef", "b": b"gh"}, baseline="0")
        for index, (fixed, lost) in enumerate(((29, 0), (0, 29))):
            for key in ("control", "scene"):
                self.assertEqual(rows[index][key + "_fixed_ms"], [fixed])
                self.assertEqual(rows[index][key + "_regressed_ms"], [lost])

    def test_matched_control_uses_tail_and_not_prefix(self):
        pcm = b"\x01\x00"
        clean = {"src": (2, pcm)}
        mixed = {"sim": {"src": bytes(4)}}
        def fake_replay(_, data):
            return [2] if data == pcm + bytes(2) else []
        with patch.object(scenes, "replay", side_effect=fake_replay):
            result = scenes.evaluate(Path(__file__), clean, mixed, True)
        self.assertEqual(result["original"]["miss"], 1)
        self.assertEqual(result["scenes"]["sim"]["lost"], 1)
        self.assertEqual(result["highpass_vs_raw"]["sim"]["lost"], 0)
