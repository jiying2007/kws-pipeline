import unittest
from tools.codex_assets.pcr02_r1_speaker_stream import assess, prepare


class SpeakerStreamTest(unittest.TestCase):
    def test_permutation_and_no_reuse(self):
        clips = [bytes([v])*32 for v in range(4)]
        seen = set()
        one = prepare(clips, [(1, b"xx")], seen)
        self.assertEqual(one, prepare(reversed(clips), [(1, b"xx")], set()))
        with self.assertRaises(ValueError):
            prepare(clips, [], seen)

    def test_missed_wrong_duplicate_and_pair(self):
        windows = [(1, 0, 1280), (2, 7680, 8960)]
        events = [(1, 640), (1, 1280), (1, 8320)]
        report = assess(events, windows, 9600)
        self.assertEqual(report, dict(hits=[1, 0], extras=events[1:], missed=[1]))
        paired = assess(events, windows, 9600, [(1, 1280), (2, 8960)])["paired"]
        self.assertEqual(paired["by_word"][1]["r1_minus_qivw_ms"], [-40])
        self.assertEqual(paired["by_word"][2]["qivw_only"], 1)
        self.assertEqual(paired["r1_extra"], events[1:])

    def test_misaligned_vendor_rejected(self):
        with self.assertRaises(ValueError):
            assess([], [(1, 0, 1280)], 1920, [(1, 641)])
