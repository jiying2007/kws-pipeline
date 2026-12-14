"""PCM16 gain and paired offset contract tests."""
import struct
import unittest
from unittest.mock import patch
from pathlib import Path

from tools.codex_assets import pcr02_r1_gain as gain


class Gain(unittest.TestCase):
    def test_endpoints_and_clipping(self):
        pcm = struct.pack("<6h", -32768, -16384, -1, 1, 16383, 32767)
        self.assertEqual(gain.scale(pcm, 0), (pcm, 0))
        self.assertEqual(gain.scale(pcm, 1),
                         (struct.pack("<6h", -32768, -32768, -2, 2, 32766, 32767), 2))
        self.assertEqual(gain.scale(pcm, -2),
                         (struct.pack("<6h", -8192, -4096, 0, 0, 4095, 8191), 0))

    def test_offsets(self):
        with patch.object(gain, "replay", return_value=[1]) as replay:
            rows = gain.measure(("near-words", 0, 0, b"\xff\x7f"), Path("dummy"))
        self.assertEqual(len(rows), 12)
        self.assertEqual([len(call.args[1]) for call in replay.call_args_list],
                         [32 * (850 + i) + 2 for i in (0, 10, 14)] * 4)
        self.assertTrue(all(row[-1] == "negative_trigger" for row in rows))
        self.assertEqual(sum(row[-2] for row in rows), 3)
