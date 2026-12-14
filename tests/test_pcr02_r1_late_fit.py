from unittest import TestCase
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_k2_rooms as rooms
from tools.codex_assets import pcr02_r1_late_fit as fit
from tools.codex_assets import pcr02_r1_late_rows as rows
from tools.codex_assets import pcr02_r1_syllable_probe as probe


class LateFitTest(TestCase):
    def test_wo_margin_never_uses_neighboring_xiao(self):
        centers = [2, 7, 12, 18]
        gaps, leads = [5.] * 24, [4.] * 24
        gaps[2] = gaps[12] = -1.
        self.assertEqual(probe.blank_margin(gaps, leads, centers, 1), "over4")
        gaps[11] = -1.
        self.assertEqual(probe.blank_margin(gaps, leads, centers, 1), "outside")
        gaps[9] = -1.
        self.assertEqual(probe.blank_margin(gaps, leads, centers, 1), "above")
        gaps[23] = 2.
        self.assertEqual(probe.blank_margin(gaps, leads, centers, 3), "near_competing")
        leads[23] = 4.01
        self.assertEqual(probe.blank_margin(gaps, leads, centers, 3), "near_clear")
        gaps[23] = 4.
        self.assertEqual(probe.blank_margin(gaps, leads, centers, 3), "within4")

    def test_single_row_uses_baseline_for_other_syllable(self):
        n = 141 * 8
        outputs = fit.branches(b"a"*n + b"b"*n, b"c"*n + b"d"*n, b"e"*n + b"f"*n)
        self.assertEqual(set(outputs), set(rows.MODELS) - {"base"})
        self.assertEqual(outputs["raw_xiao"], b"c"*n + b"b"*n)
        self.assertEqual(outputs["guard_wo"], b"a"*n + b"f"*n)
        with self.assertRaises(ValueError):
            fit.branches(b"", b"", b"")

    def test_joint_outcome_does_not_credit_repeats(self):
        seq = [(2, 720, 1200)]
        events = {name: seq for name in rows.MODELS}
        events["guard"] = seq + seq
        events["raw"] = []
        totals, mask = rows.measure(2, events)
        self.assertEqual(mask, "1011011")
        self.assertEqual(totals["guard"]["loss"], 1)
        self.assertEqual(rows.measure(0, events)[1], "1111011")

    def test_clean_alignment_requires_complete_disjoint_windows(self):
        tokens = [0, 0] + [x for k in probe.K2 for x in (k, k, 0, 0, 0)]
        self.assertEqual(probe.anchors(tokens), [2, 7, 12, 17])
        self.assertIsNone(probe.anchors(tokens[1:]))
        self.assertIsNone(probe.anchors(tokens[:-3]))
        self.assertIsNone(probe.anchors(tokens[:5] + tokens[6:]))
        self.assertIsNone(probe.anchors(tokens + [5]))

    def test_competition_distinguishes_blank_from_outside_rival(self):
        from collections import Counter, defaultdict
        try:
            import torch
        except ImportError:
            self.skipTest("Offline training dependency")
        x = torch.zeros((20, 3))
        keep = torch.zeros((20, 5))
        outside = torch.zeros(20)
        x[2, 0] = 2
        x[7, 1] = 3
        outside[7] = 4
        x[12, 0] = 4
        keep[12, 0] = 4
        x[17, :] = 1
        counts = defaultdict(Counter)
        probe.competition(torch, (x, keep, [], outside), [2, 7, 12, 17],
                          {"test": (torch.eye(2), torch.zeros(2))}, counts)
        self.assertEqual(counts["test/xiao"], {"total": 2, "above": 1, "top": 1})
        self.assertEqual(counts["test/wo"], {"total": 2, "above": 2, "top": 0})

    def test_negatives_share_all_training_rooms(self):
        train = [(1, "a", fit.NEG[0], b"negative"), (2, "b", (3, 4, 3, 4), b"positive")]
        jobs = fit.schedule(train, [])
        self.assertEqual(len(jobs), 10)
        for n, seed in enumerate(fit.ROOMS):
            for i, _, _, pcm in train:
                self.assertEqual(jobs[i, "room", n], (pcm, seed, fit.v.FIXED))
        with patch.object(fit, "ROOMS", (810002,)):
            with self.assertRaises(ValueError):
                fit.schedule(train, [])

    def test_dual_includes_accepted_only_and_blocks_training_pcm(self):
        clean = {"x": (1, b"a"), "y": (0, b"b")}
        rows = [("dev", 1, 1, b"a", "accepted"), ("dev", 2, 0, b"b", "accepted"),
                ("dev", 3, 2, b"c", "rejected"), ("dev", 4, 1, b"d", "accepted")]
        cases = rooms.select(clean, rows, [], dual=True)
        self.assertEqual({v[0] for v in cases.values()}, {"scene1", "scene0", "extra1"})
        for pcm in (b"a", b"b", b"d"):
            with self.assertRaises(ValueError):
                rooms.select(clean, rows, [(1, "a", (), pcm)], dual=True)

    def test_candidate_cannot_reuse_baseline_identity(self):
        with patch.object(rooms.s.v, "render", return_value=bytes(320)), \
                patch.object(rooms.s.a, "run", return_value=([], None)), \
                patch.object(rooms.s.t, "identity", return_value=(rooms.s.t.FOLDED, rooms.s.t.PACK)), \
                patch.object(rooms.s.t, "bounds", return_value=[]):
            with self.assertRaisesRegex(ValueError, "identity"):
                rooms.evaluate((("base", "candidate"), 1, 4, ("dev", 0),
                                ("scene1", 1, b"a"), False), candidate_model=rooms.s.LATE_FIT)
