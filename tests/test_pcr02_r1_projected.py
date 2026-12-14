import argparse
import math
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_constrained as constrained
from tools.codex_assets import pcr02_r1_projected as fit
from tools.codex_assets import pcr02_r1_room_pack as rooms


class ProjectionTest(unittest.TestCase):
    def test_constraint_rooms_disjoint(self):
        new = rooms.constraint_seeds([])
        self.assertEqual(len(set(new)), 12)
        for prior in (rooms.depth_seeds, rooms.projection_seeds, rooms.transfer_seeds):
            self.assertTrue(set(new).isdisjoint(prior([])))
        with self.assertRaises(ValueError):
            rooms.constraint_seeds(new)

    def test_false_peak_uses_restored_end_on_original_features(self):
        frames = [[1., 0., 8.], [1., 0., 7.], [0., 0., 6.]]
        for end in (1, 2, -1, 3):
            with self.subTest(end=end), patch.object(constrained.early, "study", side_effect=[
                    (frames, [(1, 0, 0)]), (None, [(1, 640)], 2)]), patch.object(
                        constrained.early, "trace", return_value=[(1, 0, end)]):
                if end == 1:
                    self.assertEqual(constrained.false_peak(None, b"", b"x"), [7., 1.])
                else:
                    with self.assertRaises(ValueError):
                        constrained.false_peak(None, b"", b"x")

    def test_multiple_restorations_preserve_prior_guards(self):
        guards = [[1., 0., 0., 1.]]
        targets = [[1., 1., 0., 1.], [1., 1., 1., 1.]]
        ref, base = [3., 4., 6., 5.], [1., 2., 3., 4.]
        result = fit.restore(ref, base, guards, targets)
        self.assertEqual(len(guards), 1)
        self.assertAlmostEqual(fit.dot(guards[0], result), fit.dot(guards[0], base))
        for target in targets:
            self.assertAlmostEqual(fit.dot(target, result), fit.dot(target, ref))
        with self.assertRaises(ValueError):
            fit.restore(ref, base, guards, targets * 2)

    def test_replay_variants(self):
        parser = argparse.ArgumentParser()
        fit.rows.variants(parser.add_mutually_exclusive_group())
        self.assertIsNone(parser.parse_args([]).candidate_model)
        for name in ("eighth", "projected", "restored", "constrained"):
            model = parser.parse_args(["--" + name]).candidate_model
            self.assertEqual(model, fit.rows.identity(getattr(fit.rows, name.upper())))
        self.assertEqual(fit.rows.identity(fit.rows.RESTORED),
                         "016b7bca32fe2ca1da07250da67f06b25ea9887f73870435305f0da2c0b6abf6")

    def test_transfer_rooms_are_new(self):
        existing = [2, 4, 8]
        old = existing + rooms.depth_seeds(existing) + rooms.projection_seeds(existing)
        new = rooms.transfer_seeds(existing)
        self.assertEqual(len(set(new) - set(old)), 24)
        with self.assertRaises(ValueError):
            rooms.transfer_seeds(new)

    def test_only_free_direction_changes(self):
        base = [1., 2., 3., 4.]
        target = [1., 1., 1., 1.]
        guards = [[1., 0., 0., 1.], [1., 1., 0., 1.]]
        result = fit.project([4.] * 4, base, target, guards)
        for v in guards:
            self.assertAlmostEqual(fit.dot(v, result), fit.dot(v, base))
        self.assertAlmostEqual(fit.dot(target, result), 16.)
        for actual, expected in zip(result, [1., 2., 9., 4.]):
            self.assertAlmostEqual(actual, expected)

    def test_degenerate_fit_rejected(self):
        a = [1., 1.]
        for guards in ([a], [[0., 0.]], [[1.]], [[math.nan, 2.]], [[0., 1.], [0., 2.]]):
            with self.subTest(guards=guards), self.assertRaises(ValueError):
                fit.project(a, a, a, guards)

    def test_identity_and_seeds(self):
        self.assertEqual(fit.rows.identity(fit.rows.PROJECTED),
                         "3dc8e6a9e680f217303aa09beaff6e372f44723f0a2c949ca2bfe2588222f6c1")
        seeds = rooms.projection_seeds(rooms.depth_seeds([]))
        self.assertEqual(len(set(seeds)), 12)
        with self.assertRaises(ValueError):
            rooms.projection_seeds(seeds)
