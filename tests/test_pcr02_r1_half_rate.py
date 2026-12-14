import struct
import unittest

from tools.codex_assets.pcr02_r1_half_rate import decimate, verdict


class HalfRate(unittest.TestCase):
    def test_filter_and_even_grid(self):
        for bad in (b"", b"x"):
            with self.assertRaises(ValueError):
                decimate(bad, False)
        self.assertEqual(decimate(struct.pack("<h", -1), True), struct.pack("<h", -1))
        pcm = struct.pack("<5h", 0, 0, 160, 0, 0)
        self.assertEqual(decimate(pcm, False), struct.pack("<3h", 0, 160, 0))
        self.assertEqual(decimate(pcm, True), struct.pack("<3h", 10, 60, 10))

    def test_chunk_seam_and_extremes(self):
        for v in (-32768, 32767):
            pcm = struct.pack("<h", v) * ((1 << 19) + 7)
            out = decimate(pcm, True)
            self.assertEqual(len(out), (1 << 19) + 8)
            self.assertEqual(out[2:-2], pcm[:len(out)-4])

    def test_only_single_k2_after_silence(self):
        self.assertEqual(verdict(2, [], [2]), "gain")
        self.assertEqual(verdict(0, [], [2]), "false")
        self.assertEqual(verdict(1, [], [2]), "false")
        self.assertEqual(verdict(2, [2], [2]), "unchanged")
        self.assertEqual(verdict(2, [1], [2]), "existing_extra")
        for retry in ([1], [2, 2], [1, 2]):
            self.assertEqual(verdict(2, [], retry), "ignored")
