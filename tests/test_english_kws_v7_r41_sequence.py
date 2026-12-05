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

    def test_log_softmax_preserves_large_common_offset(self):
        # There are three paths for [1] in two binary frames; each has P=1/4.
        # The old max + log-normalizer rounded away log(2) at these offsets,
        # resulting in P=3 instead of P=3/4.
        for offset in (0.0, 1e16, -1e16, 1e20, -1e20):
            with self.subTest(offset=offset):
                logits = [[offset, offset], [offset, offset]]
                self.assertAlmostEqual(r41.ctc_log_probability(logits, [1], 0),
                                       math.log(0.75), places=12)
                for row in r41._log_softmax(logits):
                    self.assertAlmostEqual(sum(math.exp(value) for value in row),
                                           1.0, places=12)

    def test_framewise_offsets_preserve_scores_and_alignment(self):
        # All differences remain exactly representable after the shifts.
        logits = [[0.0, 4.0, -8.0], [-8.0, 4.0, 0.0], [4.0, -8.0, 0.0]]
        shifted = [[value + offset for value in row]
                   for row, offset in zip(logits, (1e16, -1e16, 1e16))]
        expected = r41.ctc_alignment_summary(logits, [1, 2], 0)
        actual = r41.ctc_alignment_summary(shifted, [1, 2], 0)
        self.assertEqual(actual, expected)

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

    def test_conditioned_alignment_is_monotonic_with_all_declared_tokens(self):
        result = r41.ctc_alignment_summary(self.logits, [1, 2], 0)
        self.assertTrue(result["reachable"])
        self.assertEqual(len(result["tokens"]), 2)
        self.assertLess(result["tokens"][0]["expected_frame"],
                        result["tokens"][1]["expected_frame"])
        self.assertGreater(result["tokens"][0]["occupancy_frames"], 0.0)
        self.assertGreater(result["tokens"][1]["occupancy_frames"], 0.0)

    def test_conditional_occupancy_does_not_prove_completeness(self):
        # Every frame strongly favors blank. Conditional alignment still forces
        # both named tokens to occur, while their joint likelihood is tiny.
        result = r41.ctc_alignment_summary([[0.0, -100.0, -100.0]] * 4, [1, 2], 0)
        self.assertTrue(result["reachable"])
        self.assertLess(result["log_probability"], -190.0)
        self.assertTrue(all(token["occupancy_frames"] > 0.99
                            for token in result["tokens"]))
        self.assertEqual(result["alignment_conditioning"], "complete_label_sequence")
        self.assertFalse(result["completeness_verified"])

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

    def test_unequal_length_contrast_is_rejected_when_required(self):
        evidence = r41.sequence_evidence(
            self.logits,
            {"full": [[1, 2]], "partial": [[1]]},
            0,
        )
        with self.assertRaises(ValueError):
            r41.pairwise_sequence_contrasts(
                evidence, [("full", "partial")], require_equal_lengths=True)

    def test_strict_minimal_pair_matches_exhaustive_probabilities(self):
        result = r41.minimal_pair_sequence_contrast(
            self.logits, [1, 2], [2, 2], 0,
            changed_index=0, left_token=1, right_token=2)
        left = brute_force_log_probability(self.logits, [1, 2], 0)
        right = brute_force_log_probability(self.logits, [2, 2], 0)
        self.assertAlmostEqual(result["left_log_probability"], left, places=12)
        self.assertAlmostEqual(result["right_log_probability"], right, places=12)
        self.assertAlmostEqual(result["right_minus_left"], right - left, places=12)
        self.assertEqual(result["verification_scope"], "hypothesis_token_sequences_only")
        self.assertIsNone(result["decision"])
        self.assertIsNone(result["threshold"])
        self.assertFalse(result["training_authority"])

    def test_strict_minimal_pair_rejects_multiple_or_no_substitutions(self):
        for left, right in (([1, 2], [2, 1]), ([1, 2], [1, 2])):
            with self.subTest(left=left, right=right):
                with self.assertRaisesRegex(ValueError, "SINGLE_DECLARED_SUBSTITUTION"):
                    r41.minimal_pair_sequence_contrast(
                        self.logits, left, right, 0,
                        changed_index=0, left_token=1, right_token=2)

    def test_strict_minimal_pair_binds_declared_index_and_token_ids(self):
        cases = (
            (1, 1, 2, "SINGLE_DECLARED_SUBSTITUTION"),
            (0, 2, 1, "DECLARED_TOKENS"),
            (-1, 1, 2, "MINIMAL_PAIR_INDEX"),
            (2, 1, 2, "MINIMAL_PAIR_INDEX"),
            (True, 1, 2, "MINIMAL_PAIR_INDEX"),
            (0, 0, 2, "LABEL_ID"),
            (0, True, 2, "LABEL_ID"),
        )
        for index, left, right, error in cases:
            with self.subTest(index=index, left=left, right=right):
                with self.assertRaisesRegex(ValueError, error):
                    r41.minimal_pair_sequence_contrast(
                        self.logits, [1, 2], [2, 2], 0,
                        changed_index=index, left_token=left, right_token=right)

    def test_strict_minimal_pair_rejects_insertions_deletions_and_empty(self):
        for left, right in (([1], [2, 1]), ([1, 2], [2]), ([], [])):
            with self.subTest(left=left, right=right):
                with self.assertRaisesRegex(ValueError, "NONEMPTY_EQUAL_LENGTH"):
                    r41.minimal_pair_sequence_contrast(
                        self.logits, left, right, 0,
                        changed_index=0, left_token=1, right_token=2)

    def test_strict_minimal_pair_preserves_undefined_zero_probability(self):
        result = r41.minimal_pair_sequence_contrast(
            self.logits[:2], [1, 1, 2], [1, 2, 2], 0,
            changed_index=1, left_token=1, right_token=2)
        self.assertEqual(result["left_log_probability"], float("-inf"))
        self.assertEqual(result["right_log_probability"], float("-inf"))
        self.assertIsNone(result["right_minus_left"])

    def test_nonfinite_logits_are_rejected(self):
        with self.assertRaises(ValueError):
            r41.ctc_log_probability([[0.0, float("nan")]], [1], 0)


if __name__ == "__main__":
    unittest.main()
