from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_k2_rooms as k
from tools.codex_assets import pcr02_r1_first_blank as first


class K2RoomsTest(TestCase):
    def test_transfer_seeds_exclude_development_rooms(self):
        prior = k.rooms.phase_rooms([])
        seeds = k.transfer_seeds(prior)
        self.assertEqual(len(set(seeds)), 15)
        self.assertFalse(set(prior).intersection(seeds))
        with self.assertRaises(ValueError):
            k.transfer_seeds(seeds[5:6])

    def test_partial_first_pair_does_not_change_tail(self):
        pcm = b"a" * 12000 + b"b" * 6000
        with patch.object(first, "quiet_cut", side_effect=[12000, 6000]):
            clips = list(first.edits(pcm))
        self.assertEqual(len(clips), 6)
        with patch.object(first, "quiet_cut", side_effect=[12000, 6000]):
            extra = list(first.edits(pcm, True))
        self.assertEqual(len(extra), 4)
        self.assertFalse({p for _, _, p in clips} & {p for _, _, p in extra})
        for dx, gap, data in clips:
            self.assertEqual(data, pcm[:6000+dx*32] + bytes(gap*32) + pcm[12000:])
        with patch.object(first, "quiet_cut", side_effect=[12000, 1900]):
            with self.assertRaises(ValueError):
                list(first.edits(pcm))

    def test_challenge_uses_submillisecond_prefix(self):
        pcm = b"a" * 12000 + b"b" * 6000
        with patch.object(first, "quiet_cut", side_effect=[12000, 6000]):
            clips = list(first.edits(pcm, challenge=True))
        self.assertEqual([(x, g) for x, g, _ in clips],
                         [(-45, 90), (-45, 150), (45, 90), (45, 150)])
        for dx, gap, data in clips:
            self.assertEqual(data, bytes(14) + pcm[:6000+dx*32] + bytes(gap*32) + pcm[12000:])
        with self.assertRaises(ValueError):
            list(first.edits(pcm, extra=True, challenge=True))

    def test_shape_preserves_repeats_after_blank(self):
        x, w, blank, rival = ({1462: 3}, {2093: 4}, {0: 1}, {1600: 2})
        self.assertEqual(k.shape([blank, x, x, w, blank, w, rival]), "XWW-")
        self.assertEqual(k.shape([blank, blank]), "empty")

    def test_diagnosis_rejects_decoder_drift(self):
        with patch.object(k.s.v, "render", return_value=bytes(320)), \
                patch.object(k.s.a, "run", return_value=([], SimpleNamespace(stderr=b""))), \
                patch.object(k.s.t, "identity", return_value=(k.s.t.FOLDED, k.s.t.PACK)), \
                patch.object(k.rooms, "frames", return_value=[{0: 1}]), \
                patch.object(k.s.t, "bounds", side_effect=[[], [(2, 720, 1200)]]):
            with self.assertRaisesRegex(ValueError, "Trace decoder changed"):
                k.evaluate((("base", "trace"), 1, 4, ("dev", 0), ("extra", 2, b"a"), True))

    def test_pcm_and_review_split(self):
        clean = {"x": (2, b"a"), "y": (2, b"b")}
        reviewed = [("dev", 0, 2, b"a", "accepted"), ("dev", 1, 2, b"b", "rejected"),
                    ("train", 0, 2, b"c", "accepted"), ("dev", 2, 2, b"d", "accepted"),
                    ("dev", 3, 0, b"e", "accepted"), ("dev", 4, 1, b"f", "accepted"),
                    ("scene-derived", 0, 2, b"g", "accepted")]
        result = k.select(clean, reviewed, [(0, "a", (), b"c")])
        self.assertEqual(result, {("dev", 0): ("scene", 2, b"a"),
                                  ("dev", 2): ("extra", 2, b"d"),
                                  ("dev", 3): ("negative", 0, b"e")})
        for sample in (b"a", b"d"):
            with self.assertRaises(ValueError):
                k.select(clean, reviewed, [(0, "a", (), sample)])

    def test_counts_shifted_and_grid_separately(self):
        def reply(path, data, **kwargs):
            ids = [2] if path == "candidate" and len(data) % 32 == 8 else []
            return ids, None
        with patch.object(k.s.v, "render", return_value=bytes(320)), \
                patch.object(k.s.a, "run", side_effect=reply), \
                patch.object(k.s.t, "identity", return_value=(k.s.t.FOLDED, k.s.t.PACK)), \
                patch.object(k.s.t, "bounds", side_effect=lambda _, ids: [(i, 720, 1200) for i in ids]):
            _, stats, changes, _ = k.evaluate((("base", "candidate"), 1, 4, ("dev", 0),
                                               ("extra", 2, b"a"), False))
        self.assertEqual(stats["extra/grid"]["gain"], 0)
        self.assertEqual(stats["extra/shifted"]["gain"], 6)
        self.assertEqual([c[2] for c in changes], list(range(4, 480, 80)))
