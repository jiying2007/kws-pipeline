import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_tail_mask as study


class TailMask(unittest.TestCase):
    def test_cut_groups_preserve_case_counts(self):
        clips = [(2, bytes(17833*2))]*129
        tails = [b"x"*15360, b"y"*15360]
        rows = [(0, 1., 0.)]*52
        for frame, label in [(16, 3), (23, 4), (33, 3)]:
            rows[frame] = (label, 0., 0.)
        with patch.object(study.tail, "evaluate", return_value=([], [], [], ("m", "p"))), \
                patch.object(study.subprocess, "run"), patch.object(study, "parse"), \
                patch.object(study, "scores", return_value=rows):
            result = study.prefix_cuts(None, None, clips, tails)
        self.assertEqual(result["cuts"][75]["unique"], 1)
        self.assertEqual(result["cuts"][80]["unique"], 3)
        self.assertEqual(result["cuts"][120]["cases"], 34)
        self.assertEqual(result["cuts"][120]["hits"], 0)

    def test_preserves_every_unmasked_sample(self):
        pcm = bytes(range(256))*60
        masked = study.mask(pcm, 40, 80)
        self.assertEqual(masked, pcm[:1280]+bytes(1280)+pcm[2560:])
        for bounds in ((0, 0), (-1, 40), (120, 80), (160, 481)):
            with self.assertRaises(ValueError):
                study.mask(pcm, *bounds)

    def test_trace_requires_one_ordered_finite_record_per_frame(self):
        ok = "WO 0 0 0.25 0.1"
        self.assertEqual(study.scores([ok], 1), [(0, 0.25, 0.1)])
        for bad in ([], [ok, ok], ["WO 1 3 0 0"], ["WO 0 1 nan 0"], ["WO 0 6 0 0"]):
            with self.assertRaises(ValueError):
                study.scores(bad, 1)

    def test_closest_frame_must_beat_blank_and_competitor(self):
        rows = [(0, 5., 2.)]*52
        for i, token in [(16, 3), (23, 4), (33, 3)]:
            rows[i] = (token, -1., 1.)
        rows[39] = (0, 0.5, 2.)
        rows[40] = (5, -2., -0.1)
        self.assertEqual(study.diagnose(rows), ([40, 5, -2., -0.1, -0.1], []))
        rows[39] = (4, -0.2, 1.)
        self.assertEqual(study.diagnose(rows), ([39, 4, -0.2, 1., 0.2], [39]))
        rows[33] = (0, 0., 1.)
        with self.assertRaises(ValueError):
            study.diagnose(rows)
