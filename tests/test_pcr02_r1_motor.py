"""Matched room and noise controls for R1 research."""
import struct
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_motor as motor


class MotorTest(unittest.TestCase):
    def test_cross_verifies_even_excluded_sources(self):
        clean = {"x": (2, b"x"), "y": (0, b"y"), "z": (2, b"z")}
        original = {"far_motor": {key: key.encode()+bytes([i]) for i, key in enumerate(clean)}}
        rows = b"\n".join(motor.json.dumps(dict(clean_sha256=key, scene_id="far_motor",
                                               scene_seed=i)).encode() for i, key in enumerate(clean))
        def fake(pcm, seed):
            return {"room_motor": pcm+bytes([seed])}
        with patch.object(motor, "verified", return_value=rows), \
                patch.object(motor, "load", return_value=(clean, original)), \
                patch.object(motor, "render", side_effect=fake):
            checked, cases = motor.prepare(Path("."), 1, True)
            self.assertEqual(checked, 3)
            self.assertEqual([(i, j) for i, j, _, _ in cases], [(0, 0), (0, 2), (2, 0), (2, 2)])
            self.assertEqual(cases[1][-1]["room_motor"], b"x\x03")
            original["far_motor"]["y"] = b"changed"
            with self.assertRaises(ValueError):
                motor.prepare(Path("."), 0, True)

    def test_exact_renderer_and_control_lengths(self):
        source = [0, 1000, 2000, -3000] * 100
        pcm = struct.pack("<400h", *source)
        cfg = dict(distance_m=4, azimuth_deg=-90, rt60_s=0.7,
                   noise_profile="motor", snr_db=5)
        expected, _ = motor.ac.render_scene(source, cfg, seed=75, afe={})
        matrix = motor.render(pcm, 75)
        self.assertEqual(matrix["room_motor"], struct.pack(f"<{len(expected)}h", *expected))
        self.assertEqual(set(map(len, matrix.values())), {len(expected)*2})
        self.assertEqual(len(set(matrix.values())), 4)
        self.assertEqual(matrix["direct"][:360], bytes(360))
        self.assertNotEqual(matrix["direct_motor"][:360], bytes(360))
        self.assertEqual(matrix, motor.render(pcm, 75))

    def test_paired_offsets_include_negative_and_swaps(self):
        scores = dict(direct={0, 1}, room={0}, direct_motor={1}, room_motor={1})
        result = motor.summarize([(0, 0, 2, scores), (1, 1, 0, scores)], [0, 1])
        self.assertEqual(result["totals"]["room"]["k2"], 1)
        self.assertEqual(result["totals"]["room"]["negative_triggers"], 1)
        self.assertEqual(result["totals"]["direct"]["negative_triggers"], 0)
        for word in ("negative", "k2"):
            self.assertEqual(result["paired"]["room_to_room_motor"][word],
                             {"fixed": 1, "regressed": 1})
        with self.assertRaises(ValueError):
            motor.summarize([(0, 0, 2, scores)], [1])
        with self.assertRaises(ValueError):
            motor.summarize([(0, 0, 2, {"room": {1}})], [1])
