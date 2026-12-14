import importlib.util
import struct
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_tempo_fit as fit
from tools.codex_assets import pcr02_r1_tempo_pack as pack


class TempoFit(unittest.TestCase):
    def test_interpolate_exact_float_rows(self):
        a = struct.pack("<141f", *([0.25]*141))
        b = struct.pack("<141f", *([-0.75]*141))
        self.assertEqual(fit.blend(a, b, 6), struct.pack("<141f", *([-0.5]*141)))
        self.assertEqual(fit.blend(a, b, 8), b)
        for bad in (0, 9, 0.5, True):
            with self.assertRaises(ValueError):
                fit.blend(a, b, bad)
        with self.assertRaises(ValueError):
            pack.materialize(b"invalid", a, b)

    def test_pair_changes_do_not_cancel(self):
        control = dict(missed=[1, 3], extras=[(2, 640), (2, 640)])
        new = dict(missed=[2, 3], extras=[(2, 640), (2, 1280)])
        self.assertEqual(fit.paired_changes(control, new),
                         dict(gained=[1], lost=[2], added_extras=[(2, 1280)], removed_extras=[(2, 640)]))

    def test_project_only_wo(self):
        raw = bytearray(1960140)
        struct.pack_into("<f", raw, len(raw) - 560, 0.25)
        delta = bytearray(2256)
        struct.pack_into("<d", delta, 1128, 0.5)
        struct.pack_into("<d", delta, len(delta) - 8, -1.0)
        row = struct.unpack("<141f", fit.project(raw, delta))
        self.assertEqual((row[0], row[-1]), (0.75, -1.0))
        struct.pack_into("<d", delta, 0, 0.01)
        with self.assertRaises(ValueError):
            fit.project(raw, delta)
        with self.assertRaises(ValueError):
            fit.project(raw, delta[:-1])

    def test_focus_only_is_explicitly_allowed_to_overlap(self):
        train = [(9, "Uncle_Fu", (3, 4, 3, 4), b"ab")]
        with patch.object(fit.s.a, "reviewed", return_value=[("development64", 0, 2, b"ab", "accepted")]):
            with self.assertRaisesRegex(ValueError, "overlap"):
                list(fit.schedule(None, train, None))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU training")
    def test_frozen_xiao(self):
        import torch
        torch.set_num_threads(1)
        sample = (torch.ones((6, 141), dtype=torch.float64),
                  torch.zeros((6, 6), dtype=torch.float64), (3, 4, 3, 4))
        frozen, _ = fit.s.a.fit(torch, [sample], wo_only=True)
        both, _ = fit.s.a.fit(torch, [sample])
        self.assertEqual(frozen[:1128], bytes(1128))
        self.assertNotEqual(frozen[1128:], bytes(1128))
        self.assertNotEqual(both[:1128], bytes(1128))
