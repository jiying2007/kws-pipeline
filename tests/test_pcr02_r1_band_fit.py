import struct
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_band_fit as fit


class BandFit(unittest.TestCase):
    def test_classifier_ablation_keeps_bias_with_row(self):
        x, w = struct.pack("<141d", *range(141)), struct.pack("<141d", *range(141, 282))
        self.assertEqual(fit.scaled(x+w, 1), x+w)
        self.assertEqual(fit.scaled(x+w, 1, "xiao"), x+bytes(len(w)))
        self.assertEqual(fit.scaled(x+w, 1, "wo"), bytes(len(x))+w)
        self.assertEqual(struct.unpack("<282d", fit.scaled(x+w, 8))[-1], 281/8)
        with self.assertRaises(ValueError):
            fit.scaled(x+w, 3)
        with self.assertRaises(ValueError):
            fit.scaled(x+w, 2, "other")

    @patch.object(fit.adapt, "reviewed")
    def test_source_groups_are_not_the_same_as_exact_pcm_holdout(self, reviewed):
        probes = [(1, bytes([i])) for i in range(70)]
        reviewed.return_value = [
            ("train" if 38 <= i < 50 else "scene-derived" if 50 <= i < 62 else "other",
             i, word, pcm, "accepted") for i, (word, pcm) in enumerate(probes)]
        self.assertEqual(len(fit.external_indices(None, probes)), 46)
        reviewed.return_value.pop()
        with self.assertRaises(ValueError):
            fit.external_indices(None, probes)

    @patch.object(fit, "invoke")
    @patch.object(fit.soak, "score")
    @patch.object(fit.soak.field, "observed_delivery")
    def test_long_score_excludes_training_hits_but_keeps_extras(self, delivery, score, invoke):
        delivery.return_value = [1, 1, 2], [640, 1280, 7680]
        score.return_value = {}
        row = fit.long_score("study", bytes(16000), fit.ZERO, [(1, 0, 700), (2, 7000, 8000)], [0])
        self.assertEqual(row["heldout"], [0, 1])
        self.assertEqual(row["delivery"]["extras"], [(1, 1280)])

    def test_training_split_and_duplicate_target(self):
        train = [(i, "Vivian", (3, 4), bytes([i])) for i in range(8)]
        probes = [(2, bytes([100+i])) for i in range(70)]
        probes[38:42] = [(1, row[3]) for row in train[:4]]
        selected, excluded = fit.split(train+[(8, "Dylan", (1,), b"X")], probes)
        self.assertEqual(selected, train)
        self.assertEqual(excluded, [38, 39, 40, 41])
        probes[47] = probes[40]
        with self.assertRaises(ValueError):
            fit.split(train, probes)

    @patch.object(fit, "observe")
    def test_zero_delta_requires_identical_delivery(self, observe):
        observe.side_effect = [(b"hit", [640], "bounds", True, 0, 0, []),
                               (b"hit", [1280], "bounds", True, 0, 0, [])]
        with self.assertRaisesRegex(ValueError, "control difference"):
            fit.compare("base", "study", {"base": fit.ZERO}, b"x", None)

    def test_counts_preserve_missed_indices_and_duplicate_extras(self):
        def row(hit, extras, missed):
            return {k: (hit, extras, extras, missed) for k in ("base", "clean", "aug")}
        rows = [(6, row(True, 0, [])), (8, row(False, 2, [0])), (47, row(True, 0, [0]))]
        words = [1]*48
        words[47] = 2
        result = fit.summarize(rows, words)["base"]
        self.assertEqual(result["missed"], [8])
        self.assertEqual(result["common_hits"], [6, 47])
        self.assertEqual(result["matched"], [1, 1])
        self.assertEqual(result["extra"], [8, 8])
        self.assertEqual(result["disagreement"], [47])
