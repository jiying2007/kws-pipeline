"""Source-only contract tests for R41 ordered CTC evidence."""
from itertools import product
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "english_kws_v7" / "r41_sequence"))
import sequence_evidence as r41


def collapse(path, blank_id):
    result = []
    previous = None
    for token in path:
        if token != previous and token != blank_id:
            result.append(token)
        previous = token
    return result


def brute_force_log_probability(logits, labels, blank_id):
    log_probs = r41._log_softmax(logits)
    vocab_size = len(logits[0])
    total = 0.0
    for path in product(range(vocab_size), repeat=len(logits)):
        if collapse(path, blank_id) == list(labels):
            total += math.exp(sum(log_probs[t][token] for t, token in enumerate(path)))
    return math.log(total) if total > 0.0 else float("-inf")


class R41SequenceEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.logits = [
            [0.2, 0.4, -0.3],
            [0.1, 0.8, 0.2],
            [0.5, -0.2, 0.3],
        ]

    def test_exact_ctc_matches_exhaustive_path_sum(self):
        for labels in ([1], [1, 2], [1, 1], [2, 1]):
            expected = brute_force_log_probability(self.logits, labels, 0)
            actual = r41.ctc_log_probability(self.logits, labels, 0)
            self.assertAlmostEqual(actual, expected, places=12)

    def test_repeated_labels_require_intervening_blank(self):
        self.assertEqual(r41.minimum_ctc_frames([1, 1]), 3)
        self.assertEqual(r41.ctc_log_probability(self.logits[:2], [1, 1], 0),
                         float("-inf"))

    def test_empty_sequence_is_the_blank_only_path(self):
        log_probs = r41._log_softmax(self.logits)
        expected = sum(row[0] for row in log_probs)
        self.assertEqual(r41.minimum_ctc_frames([]), 0)
        self.assertAlmostEqual(r41.ctc_log_probability(self.logits, [], 0),
                               expected, places=12)
        alignment = r41.ctc_alignment_summary(self.logits, [], 0)
        self.assertTrue(alignment["reachable"])
        self.assertEqual(alignment["tokens"], [])
        self.assertAlmostEqual(alignment["log_probability"], expected, places=12)

    def test_alignment_is_monotonic_and_complete(self):
        result = r41.ctc_alignment_summary(self.logits, [1, 2], 0)
        self.assertTrue(result["reachable"])
        self.assertEqual(len(result["tokens"]), 2)
        self.assertLess(result["tokens"][0]["expected_frame"],
                        result["tokens"][1]["expected_frame"])
        self.assertGreater(result["tokens"][0]["occupancy_frames"], 0.0)
        self.assertGreater(result["tokens"][1]["occupancy_frames"], 0.0)

    def test_unreachable_alignment_is_explicit(self):
        result = r41.ctc_alignment_summary(self.logits[:2], [1, 1], 0)
        self.assertFalse(result["reachable"])
        self.assertEqual(result["log_probability"], float("-inf"))
        self.assertEqual(result["tokens"], [])

    def test_logmeanexp_preserves_zero_probability(self):
        self.assertEqual(r41.logmeanexp([float("-inf"), float("-inf")]),
                         float("-inf"))
        expected = math.log((0.2 + 0.4) / 3.0)
        actual = r41.logmeanexp([float("-inf"), math.log(0.2), math.log(0.4)])
        self.assertAlmostEqual(actual, expected, places=12)

    def test_undefined_and_one_sided_probability_contrasts(self):
        self.assertIsNone(r41.log_probability_difference(float("-inf"), float("-inf")))
        self.assertEqual(r41.log_probability_difference(float("-inf"), -2.0),
                         float("inf"))
        self.assertEqual(r41.log_probability_difference(-2.0, float("-inf")),
                         float("-inf"))
        self.assertAlmostEqual(r41.log_probability_difference(-3.0, -2.0), 1.0)

    def test_sequence_evidence_has_no_decision_or_threshold(self):
        evidence = r41.sequence_evidence(
            self.logits,
            {"VOSEN": [[1, 2]], "BOSEN_S": [[2, 1]], "UNREACHABLE": [[1, 1, 1, 1]]},
            0,
        )
        self.assertEqual(evidence["schema"], "kws-r41-sequence-evidence-v1")
        self.assertIsNone(evidence["decision"])
        self.assertIsNone(evidence["threshold"])
        self.assertEqual(evidence["training_authority"], False)
        self.assertEqual(evidence["groups"]["UNREACHABLE"]["zero_probability_variants"], 1)

    def test_sequence_evidence_accepts_empty_blank_only_variant(self):
        evidence = r41.sequence_evidence(self.logits, {"EMPTY": [[]]}, 0)
        expected = sum(row[0] for row in r41._log_softmax(self.logits))
        group = evidence["groups"]["EMPTY"]
        self.assertEqual(group["sequence_lengths"], [0])
        self.assertEqual(group["minimum_frames"], [0])
        self.assertAlmostEqual(group["logmeanexp"], expected, places=12)

    def test_equal_length_pairwise_contrast(self):
        evidence = r41.sequence_evidence(
            self.logits,
            {"VOSEN": [[1, 2]], "BOSEN_S": [[2, 1]]},
            0,
        )
        result = r41.pairwise_sequence_contrasts(
            evidence, [("VOSEN", "BOSEN_S")], require_equal_lengths=True)
        self.assertEqual(len(result), 1)
        self.assertTrue(result[0]["equal_length"])
        self.assertIsNotNone(result[0]["right_minus_left"])

    def test_unequal_length_minimal_pair_is_rejected_when_required(self):
        evidence = r41.sequence_evidence(
            self.logits,
            {"full": [[1, 2]], "partial": [[1]]},
            0,
        )
        with self.assertRaises(ValueError):
            r41.pairwise_sequence_contrasts(
                evidence, [("full", "partial")], require_equal_lengths=True)

    def test_nonfinite_logits_are_rejected(self):
        with self.assertRaises(ValueError):
            r41.ctc_log_probability([[0.0, float("nan")]], [1], 0)


if __name__ == "__main__":
    unittest.main()
