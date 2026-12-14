import unittest

from tools.codex_assets.pcr02_r1_insert import fragment, jobs


class Insert(unittest.TestCase):
    def test_energy_grid(self):
        loud = b"\x00\x80"*160
        quiet = bytes(320)
        self.assertEqual(fragment(quiet+loud+loud+quiet, 20), loud+loud)
        for data, ms in ((quiet, 10), (loud, 20), (loud, 5), (loud+b"x", 10)):
            with self.assertRaises(ValueError):
                fragment(data, ms)

    def test_donors_and_controls(self):
        data = b"\x01\x00"*4000
        clips = [(2, data)]*35 + [(0, data)]*60
        inserts = list(jobs(clips, 120))
        self.assertEqual(len(inserts), 420)
        self.assertEqual({row[2] for row in inserts}, set(range(35, 95)))
        self.assertEqual(len(list(jobs(clips, -120))), 105)
        self.assertEqual(next(jobs(clips, 0))[-1], data+bytes(8960))
