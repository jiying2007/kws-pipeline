import struct
import unittest
from unittest.mock import patch
from importlib.util import find_spec

from tools.codex_assets import pcr02_r1_overlap as overlap


def pcm(*values):
    return struct.pack(f"<{len(values)}h", *values)


class Overlap(unittest.TestCase):
    def test_pairing(self):
        self.assertEqual(overlap.pairs({"a": ["x", "y"], "b": ["z", "w"]}),
                         [("x", "z"), ("y", "w")])
        for groups in ({"a": ["x", "y"]}, {"a": ["x"], "b": ["x"]}, {"a": ["x"]}, {}):
            with self.assertRaises(ValueError):
                overlap.pairs(groups)

    @unittest.skipUnless(find_spec("numpy"), "research dependency")
    def test_mix_preserves_tails_and_avoids_int16_overflow(self):
        data = {"a": pcm(32767, -32768), "b": pcm(32767, -32768, -3)}
        for pair in [("a", "b"), ("b", "a")]:
            self.assertEqual(overlap.render([pair], data, True), pcm(32767, -32768, -2))
        self.assertEqual(overlap.render([("a", "b")], data, False),
                         pcm(16383, -16384, 16383, -16384, -2))

    @unittest.skipUnless(find_spec("numpy"), "research dependency")
    def test_control_bounds_exclude_longer_interference(self):
        args = ({"a": ["x", "y"]}, {"x": pcm(1, 4), "y": pcm(2)},
                [(1, pcm(3)), (2, pcm(-4, 3))])
        clean, a = overlap.controls(*args, False)
        mixed, b = overlap.controls(*args, True)
        self.assertEqual(a, b)
        self.assertEqual(a, [(1, 0, 1), (2, 8002, 8004)])
        self.assertEqual(clean, pcm(1, 0) + bytes(16000) + pcm(-2, 1) + bytes(16000))
        self.assertEqual(mixed, pcm(2, 2) + bytes(16000) + pcm(-1, 1) + bytes(16000))

    @unittest.skipUnless(find_spec("numpy"), "research dependency")
    def test_full_context_phase_and_silencing(self):
        order = [("a", "b"), ("c", "d"), ("e", "f")]
        data = {k: pcm(x) for k, x in zip("abcdef", range(2, 14, 2))}
        with patch.object(overlap, "offsets", return_value=[]) as calls:
            row, = overlap.isolate(None, order, data, [2])
            self.assertEqual((row["index"], row["phase"], row["offset"]), (1, 1, 1))
            self.assertEqual(calls.call_args_list[90].args, (None, pcm(3, 7, 11), 2))
            self.assertEqual(calls.call_args_list[91].args, (None, pcm(0, 7, 11), 2))
            self.assertEqual(calls.call_args_list[92].args, (None, pcm(3, 7, 0), 2))
            self.assertEqual(calls.call_args_list[93].args, (None, pcm(3, 3, 11), 2))
            self.assertEqual(calls.call_args_list[94].args, (None, pcm(3, 4, 11), 2))
        with self.assertRaises(ValueError):
            overlap.isolate(None, order, data, [4])

    def test_transitions(self):
        rows = overlap.transitions([(1, 0, 1)] * 4 + [(2, 2, 3)],
                                   {"missed": [2, 3]}, {"missed": [1, 3, 4]})
        self.assertEqual(rows[1], dict(both=1, lost=1, gained=1, neither=1))
        self.assertEqual(rows[2], dict(both=0, lost=1, gained=0, neither=0))
