import unittest

from tools.codex_assets.pcr02_r1_synthetic_window import controls, joined


class SyntheticWindowTest(unittest.TestCase):
    def test_complete_cycles_and_gap(self):
        x = [b"aa", b"bb"]
        data, starts, cycles = joined(x, 1, 69)
        self.assertEqual((cycles, len(data), starts), (2, 136, [0, 17, 34, 51]))
        self.assertEqual((data, starts, cycles), joined(x[::-1], 1, 69))
        for start in starts:
            self.assertEqual(data[start*2+2:start*2+34], bytes(32))

    def test_invalid_input(self):
        for clips in ([], [b""], [b"a"]):
            with self.assertRaises(ValueError):
                joined(clips, 0, 10)
        with self.assertRaises(ValueError):
            list(controls(bytearray(80), [0, 20], 21))

    def test_phase_and_mutes(self):
        data = bytearray(b"x"*32000)
        rows = list(controls(data, [0, 8000, 9000, 10000], 10240))
        for (_, pcm, block), absent in zip(rows, [0, 2000, 2000, 12000]):
            self.assertEqual(block, 12)
            self.assertEqual(len(pcm), 32000-3840)
            self.assertEqual(pcm.count(0), absent)
        self.assertEqual(data.count(0), 0)
        self.assertEqual(rows[1][1][12160:14160], bytes(2000))
        self.assertEqual(rows[2][1][14160:16160], bytes(2000))
