import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_human_terms as terms


class HumanTerms(unittest.TestCase):
    def test_count_clips_separately_from_callbacks_and_offsets(self):
        clips = {i: (i//2, "你好你好", None) for i in range(3)}
        clips[3] = (1, "你好米", None)
        results = {(k, mode): [] for k, (_, phrase, _) in clips.items()
                   for mode, _, _ in terms.variants(phrase)}
        results[1, "raw"] = [1, 2, 1]
        results[2, "pad10"] = [2]
        rows = terms.summarize(clips, results)
        self.assertEqual(len(rows), 5)
        raw = next(row for row in rows if row["phrase"] == "你好你好" and row["mode"] == "raw")
        self.assertEqual((raw["clips"], raw["triggered"], raw["k1"], raw["k2"]), (3, 1, 2, 1))
        self.assertEqual((raw["mean"], raw["worst"]), (0.25, 0.5))
        self.assertEqual(next(r["mean"] for r in rows if r["mode"] == "pad10"), 0.5)
        del results[0, "raw"]
        with self.assertRaises(KeyError):
            terms.summarize(clips, results)

    def test_duplicate_source_rejected(self):
        files = ["x.wav", "y.wav"]
        data = [(files, dict.fromkeys(files, "你好"), dict.fromkeys(files, b"pcm"))]
        with patch.object(terms, "held_recordings", return_value=data):
            with self.assertRaisesRegex(ValueError, "Repeated PCM"):
                terms.recordings(None)
