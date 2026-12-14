import unittest

from tools.codex_assets.pcr02_r1_room_veto import risk


def path(first=6, second=7, last=10, rival=2330, margin=4):
    rows = [{0: 1} for _ in range(first+second+last+1)]
    rows[0] = {1027: 2}
    rows[first] = {1401: 2}
    rows[first+second] = {1462: 2}
    rows[-1] = {2093: 5, rival: 5-margin}
    return rows


def check(rows):
    return risk(rows, 720, 720+480*(len(rows)-1))


class RoomVeto(unittest.TestCase):
    def test_nested_limits(self):
        self.assertEqual(check(path()), 3)
        self.assertEqual(check(path(first=8)), 2)
        self.assertEqual(check(path(second=8)), 2)
        self.assertEqual(check(path(last=9)), 1)
        self.assertEqual(check(path(margin=4.001)), 0)
        self.assertEqual(check(path(rival=1600)), 0)

    def test_exact_collapsed_sequence(self):
        rows = path()
        rows[14] = {1462: 2}
        self.assertEqual(check(rows), 3)
        rows[16] = {1462: 2}
        self.assertEqual(check(rows), 1)
        rows = path()
        rows[0] = {1401: 2}
        self.assertEqual(check(rows), 1)

    def test_aligned_subwindow_only(self):
        rows = [{0: 1}]+path()+[{0: 1}]
        self.assertEqual(risk(rows, 1200, 720+24*480), 3)
        for start, end in [(720, 721), (721, 1680), (240, 1200), (720, 720+26*480)]:
            with self.assertRaises(ValueError):
                risk(rows, start, end)
