import struct
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_partial as p


class PartialTest(unittest.TestCase):
    def test_noise_reproducible_and_saturating(self):
        tail = struct.pack("<2h", 32767, -32768)*128
        data = p.noisy_tail(tail, 5)
        self.assertEqual(data, p.noisy_tail(tail, 5))
        self.assertEqual(len(tail), len(data))
        self.assertNotEqual(data, p.noisy_tail(tail, 35))
        self.assertEqual(bytes(20), p.noisy_tail(bytes(20), 5))

    def test_cut_integrity(self):
        first = b"ab" * 40
        clip = first + bytes(32) + first[-32:]
        self.assertEqual(p.split(clip, 1, 1), (first, 112, first[-32:]))
        for bad in (clip[:-1], clip[:-2]+b"cd", first+b"cd"+clip[82:], first[:32]):
            with self.assertRaises(ValueError):
                p.split(bad, 1, 1)

    def test_matched_time(self):
        tail = struct.pack("<2h", -32768, 16000)
        views = p.windows(b"ab"+tail, 2, tail, 4)
        self.assertEqual({len(buf) for buf in views.values()}, {604*32 + 6 + 8000})
        a = 604*32
        self.assertEqual(views["prefix"][a:a+6], b"ab"+bytes(4))
        self.assertEqual(views["tail"][a:a+6], bytes(2)+tail)
        self.assertEqual(struct.unpack_from("<2h", views["quarter"], a+2), (-8192, 4000))

    def test_dependency_ends(self):
        job = ("case", (b"abcd", 2, b"cd"), 0)
        join = 600*16 + 1
        for i, j, label in ((1, join, "before"), (join, join+1, "across"),
                            (join+1, join+2, "after")):
            with patch.object(p.a, "run", return_value=([2], None)), patch.object(
                    p, "bounds", return_value=[(2, i, j)]):
                counts = p.replay(None, job)[1]
                self.assertEqual(counts[label], 1)
                self.assertEqual(counts["original"], 1)
        with patch.object(p.a, "run", return_value=([1], None)), patch.object(
                p, "bounds", return_value=[(1, 1, join)]):
            with self.assertRaises(ValueError):
                p.replay(None, job)
