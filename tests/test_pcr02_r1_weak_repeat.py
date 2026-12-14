import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_weak_repeat as audit


class WeakRepeatTest(unittest.TestCase):
    def test_silence_inputs_keep_both_clocks_and_partial_tails(self):
        from tools.codex_assets import pcr02_r1_stream as stream
        clips = [(2, b"ab"*641), (0, b"cd"*320)]
        with patch.object(stream, "development_clips", return_value=clips):
            jobs = list(audit.silence_jobs(None))
            phases = list(audit.silence_jobs(None, True))
        self.assertEqual(len(phases), 60)
        for (group, (i, ms), word), pcm, _ in phases:
            self.assertEqual(group, f"K{word}")
            self.assertEqual(pcm, bytes((1200+ms)*32)+clips[i][1]+bytes(7680))
        self.assertEqual(len(jobs), 16)
        for (group, i, word), pcm, targets in jobs:
            ms = int(group.split("/")[1])
            self.assertEqual(ms % 120, 0)
            self.assertEqual(word, clips[i][0])
            self.assertEqual(pcm, bytes(32*ms)+clips[i][1]+bytes(7680))
            self.assertEqual(targets, [])

    def test_business_callback_blocks(self):
        self.assertEqual(audit.callback_blocks([(2, 640), (1, 1920)]), [(2, 0), (1, 2)])
        for sample in (0, -640, 639, 641):
            with self.assertRaises(ValueError):
                audit.callback_blocks([(2, sample)])

    def test_context_windows_preserve_phase_and_complete_blocks(self):
        clips = [(0, bytes(200002))] + [(2, bytes(1280))] * 70
        with patch.object(audit.fit, "shuffled_datasets", return_value=[("probe", clips)] * 45):
            windows = list(audit.context_windows(None))
        self.assertEqual(len(windows), 8)
        for _, index, pcm, (_, a, b) in windows:
            self.assertEqual(len(pcm) % 1280, 0)
            self.assertEqual((100001 + index*640 - a) % 1920, 0)
            self.assertLessEqual(b, len(pcm)//2)

    def test_next_orders_keep_absolute_indices(self):
        with patch.object(audit.fit, "shuffled_datasets",
                          side_effect=lambda root, n: [(i, [(2, bytes([i, 0]))]) for i in range(n)]):
            jobs = list(audit.order_jobs(None, 24))
        self.assertEqual([j[0] for j in jobs], list(range(24, 48)))
        self.assertEqual(jobs[-1], (47, bytes([47, 0]), [(2, 0, 1)]))

    def test_targets_preserve_negative_context(self):
        clips = [(0, bytes(320)), (2, bytes(640)), (0, bytes(320)), (1, bytes(1280))]
        self.assertEqual(audit.targets_for(clips), [(2, 160, 480), (1, 640, 1280)])

    def test_wrong_frontend_stops_comparison(self):
        with patch.object(audit.fit.s.a, "run", return_value=([], None)), \
                patch.object(audit.fit.s.t, "identity", return_value=(audit.PACK, "wrong")):
            with self.assertRaisesRegex(ValueError, "frontend"):
                audit.replay(None, audit.PACK, bytes(1280))

    def test_requires_live_delivery(self):
        with patch.object(audit.fit.s.a, "run", return_value=([2], "trace")) as call, \
                patch.object(audit.fit.s.t, "identity", return_value=(audit.PACK, audit.fit.s.t.PACK)), \
                patch.object(audit.fit.feed.field, "observed_delivery", return_value=([2], [640])) as observed:
            self.assertEqual(audit.replay("exe", audit.PACK, bytes(1280)), ("trace", [(2, 640)]))
            observed.assert_called_once_with("trace", 640, "block")
            call.assert_called_once_with("exe", bytes(1280), "--live-delivery", expected_model=audit.PACK)
