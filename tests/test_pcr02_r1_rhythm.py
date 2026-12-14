import unittest

from tools.codex_assets.pcr02_r1_rhythm import quiet_cut, compare


class Rhythm(unittest.TestCase):
    def test_quiet_cut(self):
        self.assertEqual(quiet_cut(bytes(9600)), 4800)
        loud = b"\x00\x80"
        self.assertEqual(quiet_cut(loud*2640 + bytes(640) + loud*1840), 5600)
        for pcm in (bytes(1918), bytes(1921)):
            with self.assertRaises(ValueError):
                quiet_cut(pcm)

    def test_compare(self):
        self.assertEqual(compare([2], [2])["lost"], 0)
        self.assertEqual(compare([], [2])["gained"], 1)
        for ids in ([1], [2, 2], []):
            row = compare([2], ids)
            self.assertEqual(row["lost"], 1)
            self.assertEqual(row["unexpected"], int(bool(ids)))
