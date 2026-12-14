import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_onset_pair as onset, pcr02_r1_margin as margin


class OnsetPairTest(unittest.TestCase):
    def setUp(self):
        self.clips = [("test", i, onset.LABELS.get(i), bytes([i, 1]), "accepted")
                      for i in range(130)]

    def test_sample_offsets_preserve_frame_and_block_phase(self):
        jobs = list(onset.cases(self.clips, (143, 144)))
        self.assertEqual(len(onset.lengths(jobs)), 36)
        self.assertEqual(jobs[1][-1], bytes(288) + self.clips[24][3] + bytes(16000))
        self.assertEqual(jobs[3][-1], bytes(19200) + jobs[1][-1])
        self.assertEqual(jobs[0][-1], jobs[1][-1][2:])
        for key, size in onset.lengths(jobs).items():
            self.assertEqual(set(onset.pair.sample_identity(key, size)),
                             {"protocol", "samples", "pcm_sha256", "library_sha256", "resource_sha256"})

    def test_mismatched_label_or_duplicate_refused(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            onset.lengths(onset.cases(self.clips, (0, 0)))
        self.clips[24] = ("test", 24, 0, bytes(2), "accepted")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            onset.lengths(onset.cases(self.clips))

    def test_protected_model_is_explicit_and_no_fallback(self):
        with patch.object(margin, "replay", side_effect=ValueError("model")), \
                patch.object(margin.feed, "observe", return_value=(None, [], [])) as old:
            with self.assertRaisesRegex(ValueError, "model"):
                margin.events("binary", b"pcm", True)
            old.assert_not_called()
            self.assertEqual(margin.events("binary", b"pcm", False), [])
