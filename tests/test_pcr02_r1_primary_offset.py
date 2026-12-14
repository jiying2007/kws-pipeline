import struct
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_primary_offset as offset
from tools.codex_assets import pcr02_r1_suffix_fit as fit
from tools.codex_assets import pcr02_r1_suffix_pack as pack


class PrimaryOffsetTests(unittest.TestCase):
    def test_room_projection_preserves_constrained_directions(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("Offline fitting requires numpy")
        target = [1., 1.] + [0.]*138
        fixed = [1., 0.] + [0.]*138
        delta = fit.solve([target], [fixed], [fixed])
        self.assertAlmostEqual(delta[0], 0.)
        self.assertAlmostEqual(delta[1], 1.)
        with self.assertRaisesRegex(ValueError, "dependent"):
            fit.solve([target], [fixed], [fixed, fixed])

    def test_protected_pack_identity(self):
        from hashlib import sha256
        rows = offset.rows
        identity = f"pcr02-protected-v1:{pack.PACK}:{rows.early.adapt.MODEL}:{rows.PHASE_GUARD}"
        self.assertEqual(sha256(identity.encode()).hexdigest(), fit.PACKED_EVENT)
        self.assertEqual(pack.ROW, fit.PACKED_ROW)
        self.assertEqual(len(set(sum(fit.ROOM_LOSSES, ()))), 6)
        with self.assertRaisesRegex(ValueError, "Unexpected source"):
            pack.materialize(b"", b"", bytes(564))

    def test_projection_penalizes_guard_direction(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("Offline fitting requires numpy")
        target = [1., 1.] + [0.]*138
        guard = [0., 1.] + [0.]*138
        delta = fit.solve([target], [guard])
        self.assertAlmostEqual(delta[0], 17 * delta[1])
        self.assertGreater(delta[1], 0.)
        self.assertTrue(numpy.all(delta[2:] == 0))
        with self.assertRaises(ValueError):
            fit.solve([target[:-1]], [guard])

    def test_dual_requires_explicit_mode_marker(self):
        proc = SimpleNamespace(stdout=b"", stderr=b"TEMPO_COUNTS 2 2 2\n")
        with patch.object(offset.early.adapt, "run", return_value=(None, proc)):
            with self.assertRaisesRegex(ValueError, "dual"):
                fit.invoke("tool", bytes(2400), bytes(1128))

    def replay(self, log):
        early = offset.early
        proc = SimpleNamespace(stdout=b"", stderr=log)
        with patch.object(early.adapt, "run", return_value=(None, proc)) as run, \
                patch.object(early.clock.pending, "identity", return_value=(early.pack.PACK, early.fit.s.t.PACK)), \
                patch.object(early.clock.field, "observed_delivery", return_value=([], [])):
            result = offset.probe("tool", bytes(564), 2, bytes(2400))
            run.assert_called_once_with("tool", bytes(2400), "--primary-offset-live",
                                        bytes(564) + struct.pack("<f", 2), expected_model=early.pack.PACK)
            return result

    def test_complete_frame_coverage(self):
        self.assertEqual(self.replay(b"PRIMARY_OFFSET 2\nTEMPO_COUNTS 2 2 2\n"), (b"", [], []))

    def test_reject_wrong_offset_and_incomplete_coverage(self):
        for log in (b"PRIMARY_OFFSET 1\nTEMPO_COUNTS 2 2 2\n",
                    b"PRIMARY_OFFSET 2\nTEMPO_COUNTS 2 1 1\n",
                    b"TEMPO_COUNTS 2 2 2\n"):
            with self.subTest(log=log), self.assertRaises(ValueError):
                self.replay(log)
