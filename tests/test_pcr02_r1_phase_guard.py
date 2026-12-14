import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_phase_guard as guard


class GuardTest(unittest.TestCase):
    def test_guard_rooms(self):
        pack = guard.phase.stream.pack
        rooms = pack.guard_seeds([])
        self.assertEqual(len(set(rooms)), 18)
        for generate in (pack.depth_seeds, pack.projection_seeds, pack.transfer_seeds,
                         pack.constraint_seeds):
            self.assertTrue(set(rooms).isdisjoint(generate([])))
        with self.assertRaises(ValueError):
            pack.guard_seeds(rooms)

    def test_peak_window_includes_predecessor(self):
        for eligible, count in ((1, 2), (0, 2), (1, 3), (1, 0)):
            frames = [[eligible, 3.] + [2.]*140, [1., 4.] + [5.]*140]
            with self.subTest(eligible=eligible, count=count), patch.object(
                    guard.early, "study", side_effect=[(frames, []), (None, [(1, 1280)], 2)]), patch.object(
                    guard.early, "trace", return_value=[(1, 0, 1)]):
                if eligible and count == 2:
                    actual = guard.peaks(None, b"x", b"ab", count)
                    self.assertEqual(actual, [[2.]*140+[1.], [5.]*140+[1.]])
                else:
                    with self.assertRaises(ValueError):
                        guard.peaks(None, b"x", b"ab", count)

    def test_unknown_digest_rejected(self):
        with self.assertRaises(ValueError):
            guard.rows.save_verified(None, bytes(564), guard.sha256(bytes(564)).hexdigest())
