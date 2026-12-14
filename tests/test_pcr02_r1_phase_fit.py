import importlib.util
import struct
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_phase_fit as fit


class PhaseFitTests(unittest.TestCase):
    def test_history_holds_residue_and_tail(self):
        def replay(binary, model, data):
            self.assertTrue(data.endswith(b"ab" + bytes(16000)))
            offset = (len(data)-16002)//2
            return None, [(1, 640)] if offset % 1920 == 355 else []

        with patch.object(fit.early.clock.audit, "replay", side_effect=replay) as run:
            groups = fit.phase.history(None, None, b"ab")
        self.assertEqual(run.call_count, 144)
        self.assertEqual(list(groups.values()), [[355]] * 9)

    def test_normalize_multiple_hops(self):
        ref = fit.phase.normalized([(1, 43, 70)], 10)
        for i in range(4):
            self.assertEqual(fit.phase.normalized([(1, 43+i, 70+i)], 10+480*i), ref)
        self.assertEqual(fit.phase.normalized([], 10), [])

    def test_fit_uses_base_trigger_position(self):
        frames = [[1., 2., 3.], [1., 2., 4.]]
        with patch.object(fit.early, "study", side_effect=[
                (None, [(1, 1280)], 2), (frames, [])]), patch.object(
                    fit.early, "trace", return_value=[(1, 0, 1)]):
            self.assertEqual(fit.example(None, b"x", b"ab", False), ([4., 1.], -1.))
        with patch.object(fit.early, "study", return_value=(None, [], 2)), patch.object(
                fit.early, "trace", return_value=[]):
            self.assertIsNone(fit.example(None, b"x", b"ab", True))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "Numerical fit requires numpy")
    def test_residual_and_class_requirements(self):
        x = [1.] + [0.]*140
        y = [0., 1.] + [0.]*139
        row, counts = fit.train(bytes(564), [(x, .3), None, (y, -1.)])
        a, b, *rest = struct.unpack("<141f", row)
        self.assertAlmostEqual(a, .3/101)
        self.assertAlmostEqual(b, -1./101)
        self.assertFalse(any(rest))
        self.assertEqual(sum(counts.values()), 2)
        for samples in ([(x, .3)], [(x, .3), (x[:-1], -1.)], [None]):
            with self.assertRaises(ValueError):
                fit.train(bytes(564), samples)
