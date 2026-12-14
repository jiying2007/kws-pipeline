import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_prefix_confirm as probe


class PrefixConfirm(unittest.TestCase):
    def test_fold_preserves_blank_separated_repeats(self):
        def point(labels):
            return probe.anchor([(i, 0, 0) for i in labels])
        self.assertEqual(point([1, 3, 3, 0, 4, 4, 0, 3, 4, 3]), 720+7*480)
        self.assertIsNone(point([3, 4, 0, 4, 3]))
        self.assertIsNone(point([3, 4, 5, 3]))

    def test_replace_after_delay_and_skip_short_input(self):
        data = b"aa"*3000
        self.assertEqual(probe.truncated(data, 1000), data[:4880]+bytes(1120))
        self.assertIsNone(probe.truncated(data, 1560))

    def test_challenge_is_recomputed_on_changed_audio(self):
        clips = [(0, bytes(12000)), (2, b"aa"*6000)]
        jobs = list(probe.inputs(clips, [b"bc"], {1: 5000}, True))
        self.assertEqual([j[0] for j, _ in jobs], ["-180", "-120", "-60", "0"])
        self.assertEqual([len(pcm)//2 for _, pcm in jobs], [2121, 3081, 4041, 5001])

    def test_new_event_requires_independent_confirmation(self):
        clips = [(2, b"ab"*5000)]
        def observe(_, data):
            return ([(2, 3200)] if data.endswith(bytes(2)) else []), 1000
        def check(_, data, dual):
            words = [2] if data.endswith(bytes(2)) else []
            return words, [3200] if words else [], [], ("model", "pack")
        with patch.object(probe, "observe", side_effect=observe), \
                patch.object(probe.tail, "evaluate", side_effect=check) as replay:
            report = probe.study(None, None, clips, [b"cd"], False)
            self.assertEqual(report["changes"], [["word2", 0, 0, 1000, 3200]])
            self.assertEqual(replay.call_count, 2)
            replay.side_effect = lambda *args: ([], [], [], ("model", "pack"))
            with self.assertRaisesRegex(ValueError, "SDK disagrees"):
                probe.study(None, None, clips, [b"cd"], False)

    def test_existing_event_suppresses_second_pass(self):
        with patch.object(probe, "observe", return_value=([(2, 3200)], 1000)) as observe:
            report = probe.study(None, None, [(2, bytes(8000))], [bytes(320)], False)
            observe.assert_called_once()
            self.assertEqual(report["groups"]["word2"]["attempt"], 0)

    def test_challenge_controls_silence_one_side_without_shifting(self):
        audio = b"ab"*6000
        suffix = b"cd"*7680
        seen = []
        def check(_, data, dual):
            seen.append(data)
            if data.startswith(b"ab") and b"cd" in data and data.endswith(bytes(2)):
                return [2], [7040], [], ("model", "pack")
            return [], [], [], ("model", "pack")
        def observe(_, data):
            return ([(2, 7040)] if b"cd" in data and data.endswith(bytes(2)) else []), 5000
        with patch.object(probe, "observe", side_effect=observe), \
                patch.object(probe.tail, "evaluate", side_effect=check):
            report = probe.study(None, None, [(2, audio)], [suffix], True)
        self.assertEqual(len(report["controls"]), 4)
        self.assertEqual(seen[-2], audio[:10000]+bytes(len(suffix)))
        self.assertEqual(seen[-1], bytes(10000)+suffix[:2880]+bytes(len(suffix)-2880))
        self.assertEqual(report["controls"][-1], [0, 0, "0", 5000, [], []])
