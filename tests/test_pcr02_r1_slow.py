import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_slow as slow


class SlowRepeat(unittest.TestCase):
    def test_slow_join_transforms_whole_sources_before_cut(self):
        clips = [(1, b"x" * 20, "accepted"), (7, b"y" * 20, "accepted")]
        with patch.object(slow, "transform", side_effect=lambda pcm, rate, ff: pcm * 2) as transform, \
                patch.object(slow.human, "edges", return_value=(0, 40)) as edges, \
                patch.object(slow.human, "quiet_cut", return_value=20):
            rows = dict(slow.joins(clips, "ffmpeg"))
        self.assertEqual(transform.call_count, 2)
        transform.assert_any_call(b"x" * 20, 80, "ffmpeg")
        edges.assert_any_call(b"y" * 40)
        self.assertEqual(rows[7, 1, 0], b"y" * 20 + b"x" * 20 + bytes(16000))

    def test_joins_exclude_self_and_rejected(self):
        clips = [(0, b"a" * 20, "accepted"), (2, b"b" * 20, "accepted"),
                 (3, b"c" * 20, "rejected")]
        with patch.object(slow.human, "edges", return_value=(4, 16)), patch.object(
                slow.human, "quiet_cut", return_value=6):
            rows = dict(slow.joins(clips))
        self.assertEqual(set(rows), {(i, j, gap) for i, j in [(0, 2), (2, 0)] for gap in (0, 300, 600)})
        self.assertEqual(rows[0, 2, 300], b"a" * 10 + bytes(9600) + b"b" * 10 + bytes(16000))

    def test_focus_and_controls(self):
        clips = [(1, b"ab", "accepted"), (43, b"xy", "accepted")]
        with patch.object(slow, "transform", side_effect=lambda pcm, rate, ff: pcm):
            rows = dict(slow.tempo(clips, None))
        self.assertEqual(len(rows), 33 * len(slow.RATES))
        self.assertEqual(rows[43, None, 29], bytes(928) + b"xy" + bytes(16000))
        self.assertNotIn((1, None, 29), rows)

    def test_only_new_single_k2_counted(self):
        self.assertEqual(slow.compare([], [(2, 640)]), "added_k2")
        self.assertEqual(slow.compare([(2, 640)], [(2, 1280)]), "other_change")
        self.assertEqual(slow.compare([(2, 640)], []), "other_change")
        self.assertEqual(slow.compare([], [(1, 640)]), "other_change")
        self.assertEqual(slow.compare([], [(2, 640), (2, 1280)]), "other_change")
