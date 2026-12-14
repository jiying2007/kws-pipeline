import struct
import unittest

from tools.codex_assets import pcr02_r1_pcm_depth as depth


class DepthTest(unittest.TestCase):
    def test_holdout_seeds(self):
        from tools.codex_assets.pcr02_r1_room_pack import depth_seeds
        seeds = depth_seeds([])
        self.assertEqual(len(set(seeds)), 6)
        with self.assertRaises(ValueError):
            depth_seeds(seeds[:1])

    def test_signed_pcm_clamping_and_ties(self):
        fmt = "<11h"
        pcm = struct.pack(fmt, -32768, -32767, -9, -8, -1, 0, 7, 8, 15, 32759, 32767)
        for nearest, expected in (
            (False, (-32768, -32768, -16, -16, -16, 0, 0, 0, 0, 32752, 32752)),
            (True, (-32768, -32768, -16, 0, 0, 0, 0, 16, 16, 32752, 32752)),
        ):
            result = depth.reduced(pcm, 12, nearest)
            self.assertEqual(result, struct.pack(fmt, *expected))
            self.assertEqual(depth.reduced(result, 12, nearest), result)

    def test_invalid_pcm_or_depth(self):
        for pcm, bits in ((b"", 12), (b"a", 12), (b"ab", 1), (b"ab", 16)):
            with self.assertRaises(ValueError):
                depth.reduced(pcm, bits, False)

    def test_event_changes(self):
        one = [(1, 640)]
        self.assertEqual(depth.compare(0, [], one)["added"], 1)
        self.assertEqual(depth.compare(1, one, one + one)["removed"], 1)
        self.assertEqual(depth.compare(2, one, [(2, 640)])["added"], 1)
        self.assertEqual(depth.compare(1, one, [(1, 1280)])["timing"], 1)
        self.assertEqual(depth.compare(0, one, [(2, 1280)])["timing"], 0)

    def test_two_distinct_lanes_same_word_at_callback(self):
        a = [(1, 640), (1, 1280)]
        self.assertEqual(depth.majority([a, [(2, 1280)], []]), [])
        self.assertEqual(depth.majority([a, [], [(1, 3200)]]), [(1, 3200)])
        self.assertEqual(depth.majority([a, [], [(1, 3201)]]), [])
        self.assertEqual(depth.majority([[(2, 640)]] * 3), [(2, 640)])
