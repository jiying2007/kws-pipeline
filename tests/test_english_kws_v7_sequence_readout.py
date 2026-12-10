"""Constructed-only tests: no model, audio, weight, or project logit payloads."""
from itertools import product
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.english_kws_v7.sequence_readout import ReadoutError, evaluate_stream, read_f32_verified
from research.english_kws_v7.sequence_readout import readout
from research.english_kws_v7.r41_sequence import sequence_evidence as r41


def fixture():
    tokens = [(1,), (2,), (1, 1), (1, 2), (2, 1), (2, 2),
              (1, 1, 1), (1, 1, 2), (1, 2, 1), (1, 2, 2),
              (2, 1, 1), (2, 1, 2), (2, 2, 1), ()]
    hypotheses = [{"id": "H" + str(i), "token_ids": value} for i, value in enumerate(tokens)]
    logits = [[0.2, 0.7, -0.1], [-0.3, 0.2, 0.8], [0.6, -0.4, 0.1],
              [0.2, 0.3, -0.1], [0.1, -0.5, 0.4]]
    return logits, hypotheses, {"single": ["H0", "H1"], "pairs": ["H2", "H3", "H4", "H5"]}


def collapse(path):
    result, previous = [], None
    for token in path:
        if token and token != previous:
            result.append(token)
        previous = token
    return tuple(result)


def exhaustive_probabilities(logits):
    # Independent direct probability normalization and enumeration.
    rows = []
    for row in logits:
        exponentials = [math.exp(value) for value in row]
        normalizer = math.fsum(exponentials)
        rows.append([value / normalizer for value in exponentials])
    result = {}
    for path in product(range(len(rows[0])), repeat=len(rows)):
        mass = math.prod(rows[t][token] for t, token in enumerate(path))
        labels = collapse(path)
        result[labels] = result.get(labels, 0.0) + mass
    return result


class FixedSequenceReadoutTests(unittest.TestCase):
    def test_exact_scores_and_unique_coverage_match_exhaustive_paths(self):
        logits, hypotheses, families = fixture()
        result = evaluate_stream(logits, hypotheses, families)
        exact = exhaustive_probabilities(logits)
        for item in result["hypotheses"]:
            expected = math.log(exact[tuple(item["token_ids"])])
            self.assertAlmostEqual(item["log_probability"], expected, places=12)
        coverage = math.fsum(exact[tuple(item["token_ids"])] for item in hypotheses)
        self.assertAlmostEqual(result["coverage"]["log_probability"], math.log(coverage), places=12)
        self.assertAlmostEqual(result["coverage"]["complement_probability"], 1.0 - coverage, places=12)

    def test_real_call_counts_and_recurrence_updates(self):
        logits, hypotheses, families = fixture()
        watched = {r41.sequence_evidence.__code__: "entry",
                   r41._log_softmax.__code__: "softmax",
                   r41._ctc_log_probability_from_log_probs.__code__: "helper",
                   r41.ctc_alignment_summary.__code__: "alignment"}
        observed = dict.fromkeys(watched.values(), 0)
        previous = sys.getprofile()
        def profile(frame, event, arg):
            if event == "call" and frame.f_code in watched:
                observed[watched[frame.f_code]] += 1
        try:
            sys.setprofile(profile)
            result = evaluate_stream(logits, hypotheses, families)
        finally:
            sys.setprofile(previous)
        self.assertEqual(observed, {"entry": 1, "softmax": 1, "helper": 14, "alignment": 0})
        expected = {"sequence_evidence_calls": 1, "log_softmax_calls": 1,
                    "ctc_probability_helper_evaluations": 14, "nonempty_forward_dp_evaluations": 13,
                    "empty_all_blank_direct_sums": 1, "unreachable_shortcuts": 0,
                    "nonempty_recurrence_state_updates": 300,
                    "forward_backward_calls": 0, "new_neural_calls": 0}
        self.assertEqual(result["counts"], expected)

    def test_isolated_wrapper_does_not_patch_core_globals(self):
        logits, hypotheses, families = fixture()
        names = ("sequence_evidence", "_log_softmax", "_ctc_log_probability_from_log_probs")
        before = {name: getattr(r41, name) for name in names}
        first = evaluate_stream(logits, hypotheses, families)
        second = evaluate_stream(logits, hypotheses, families)
        self.assertEqual(first, second)
        for name, value in before.items():
            self.assertIs(getattr(r41, name), value)

    def test_metadata_repeats_and_json_safe_output(self):
        result = evaluate_stream(*fixture())
        repeated = next(value for value in result["hypotheses"] if value["id"] == "H6")
        self.assertEqual((repeated["U"], repeated["repeat_count"], repeated["minimum_ctc_frames"]), (3, 2, 5))
        self.assertEqual(len(result["families"]["pairs"]["members"]), 4)
        self.assertFalse(result["coverage"]["empty_transcript_is_background"])
        self.assertIsNone(result["decision"])
        self.assertIsNone(result["threshold"])
        self.assertFalse(result["promotion_allowed"])
        self.assertFalse(result["qualification"])
        json.dumps(result, allow_nan=False)

    def test_family_strict_ranks_ties_include_self_and_margin_sign(self):
        result = readout._family("F", ["A", "B", "C"], {"A": -1.0, "B": -1.0, "C": -2.0})
        a, b, c = result["members"]
        self.assertEqual((a["strict_rank"], a["tie_count"], a["unique_top"], a["margin_vs_best_other"]),
                         (1, 2, False, 0.0))
        self.assertEqual((c["strict_rank"], c["tie_count"], c["margin_vs_best_other"]), (3, 1, -1.0))
        self.assertEqual(a, {**b, "id": "A"})

    def test_no_epsilon_tie_or_margin_threshold(self):
        lower = math.nextafter(-1.0, float("-inf"))
        result = readout._family("F", ["A", "B"], {"A": -1.0, "B": lower})
        self.assertTrue(result["members"][0]["unique_top"])
        self.assertEqual(result["members"][0]["tie_count"], 1)
        self.assertGreater(result["members"][0]["margin_vs_best_other"], 0.0)

    def test_all_zero_family_does_not_invent_a_winner(self):
        result = readout._family("F", ["A", "B"], {"A": float("-inf"), "B": float("-inf")})
        self.assertTrue(result["all_zero_probability"])
        self.assertFalse(result["preference_defined"])
        for member in result["members"]:
            self.assertIsNone(member["strict_rank"])
            self.assertIsNone(member["margin_vs_best_other"])
            self.assertFalse(member["unique_top"])
            self.assertEqual(member["tie_count"], 2)

    def test_coverage_complement_near_one_uses_stable_expression(self):
        result = readout._coverage([-1e-14] + [-1000.0] * 13, 5, 7)
        self.assertAlmostEqual(result["log_complement_probability"], math.log(-math.expm1(-1e-14)), places=12)
        self.assertEqual(result["complement_probability"], -math.expm1(-1e-14))

    def test_finite_log_coverage_survives_linear_underflow(self):
        result = readout._coverage([-1000.0] * 14, 5, 7)
        self.assertTrue(math.isfinite(result["log_probability"]))
        self.assertEqual(result["probability"], 0.0)
        self.assertEqual(result["probability_status"], "linear_underflow")
        self.assertEqual(result["complement_status"], "rounded_to_one")

    def test_positive_rounding_residual_is_not_clipped(self):
        result = readout._coverage([1e-15] + [-1000.0] * 13, 5, 7)
        self.assertGreater(result["log_probability"], 0.0)
        self.assertIsNone(result["log_complement_probability"])
        self.assertIsNone(result["complement_probability"])
        self.assertEqual(result["complement_status"], "undefined_positive_rounding_residual")
        with self.assertRaisesRegex(ReadoutError, "COVERAGE_EXCEEDS_ONE"):
            readout._coverage([0.01] + [-1000.0] * 13, 5, 7)

    def test_zero_complement_has_explicit_computed_precision_status(self):
        result = readout._coverage([0.0] + [-1000.0] * 13, 5, 7)
        self.assertIsNone(result["log_complement_probability"])
        self.assertEqual(result["complement_probability"], 0.0)
        self.assertEqual(result["complement_status"], "zero_at_computed_precision")

    def test_duplicate_token_tuples_and_ids_are_rejected(self):
        for mode in ("tuple", "id", "empty"):
            logits, hypotheses, families = fixture()
            if mode == "tuple":
                hypotheses[1]["token_ids"] = hypotheses[0]["token_ids"]
            elif mode == "id":
                hypotheses[1]["id"] = hypotheses[0]["id"]
            else:
                hypotheses[1]["token_ids"] = []
            with self.subTest(mode=mode), self.assertRaises(ReadoutError):
                evaluate_stream(logits, hypotheses, families)

    def test_exact_hypothesis_number_and_one_empty_are_required(self):
        logits, hypotheses, families = fixture()
        with self.assertRaisesRegex(ReadoutError, "FOURTEEN"):
            evaluate_stream(logits, hypotheses[:-1], families)
        hypotheses[-1]["token_ids"] = [2, 2, 2]
        with self.assertRaisesRegex(ReadoutError, "ONE_EMPTY"):
            evaluate_stream(logits, hypotheses, families)

    def test_labels_require_builtin_nonblank_int(self):
        for token in (True, 1.0, "1", 0, -1, 3):
            logits, hypotheses, families = fixture()
            hypotheses[0]["token_ids"] = [token]
            with self.subTest(token=token), self.assertRaisesRegex(ReadoutError, "TOKEN_IDS"):
                evaluate_stream(logits, hypotheses, families)

    def test_bad_family_members_are_rejected(self):
        for members in (["H0"], ["H0", "H0"], ["H0", "missing"], ["H0", "H13"]):
            logits, hypotheses, _ = fixture()
            with self.subTest(members=members), self.assertRaises(ReadoutError):
                evaluate_stream(logits, hypotheses, {"F": members})

    def test_unreachable_hypothesis_is_rejected_before_ctc(self):
        logits, hypotheses, families = fixture()
        with mock.patch.object(readout, "_counted_evidence") as call:
            with self.assertRaisesRegex(ReadoutError, "REACHABLE"):
                evaluate_stream(logits[:-1], hypotheses, families)
            call.assert_not_called()

    def test_invalid_matrix_is_rejected_before_ctc(self):
        for invalid in (float("nan"), float("inf"), True, "0.5", readout.F32_MAX * 2.0, 10**1000):
            logits, hypotheses, families = fixture()
            logits[0][0] = invalid
            with self.subTest(kind=type(invalid).__name__), self.assertRaises(ReadoutError):
                evaluate_stream(logits, hypotheses, families)
        logits, hypotheses, families = fixture()
        logits[0].pop()
        with self.assertRaisesRegex(ReadoutError, "RECTANGULAR"):
            evaluate_stream(logits, hypotheses, families)


class F32ReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "logits.f32"
        self.values = [0.0, 1.25, -2.5, 0.5, -1.0, 3.0]
        self.raw = struct.pack("<6f", *self.values)
        self.path.write_bytes(self.raw)
        self.pin = {"path": str(self.path), "bytes": len(self.raw),
                    "sha256": hashlib.sha256(self.raw).hexdigest()}

    def test_reads_once_and_decodes_little_endian_f32(self):
        original = Path.read_bytes
        with mock.patch.object(Path, "read_bytes", autospec=True, side_effect=original) as read:
            rows = read_f32_verified(self.pin, 2, classes=3)
            self.assertEqual(rows, [tuple(self.values[:3]), tuple(self.values[3:])])
            read.assert_called_once_with(self.path)

    def test_hash_mismatch_is_not_retried(self):
        pin = {**self.pin, "sha256": "0" * 64}
        original = Path.read_bytes
        with mock.patch.object(Path, "read_bytes", autospec=True, side_effect=original) as read:
            with self.assertRaisesRegex(ReadoutError, "PAYLOAD_SHA256"):
                read_f32_verified(pin, 2, classes=3)
            self.assertEqual(read.call_count, 1)

    def test_wrong_registered_geometry_never_opens_payload(self):
        with mock.patch.object(Path, "read_bytes") as read:
            with self.assertRaisesRegex(ReadoutError, "FRAME_BYTES"):
                read_f32_verified(self.pin, 3, classes=3)
            read.assert_not_called()

    def test_actual_wrong_length_is_rejected(self):
        self.path.write_bytes(self.raw[:-1])
        with self.assertRaisesRegex(ReadoutError, "ACTUAL_FRAME_BYTES"):
            read_f32_verified(self.pin, 2, classes=3)

    def test_nonfinite_payload_is_rejected_after_its_valid_hash(self):
        raw = struct.pack("<6f", float("nan"), *self.values[1:])
        self.path.write_bytes(raw)
        pin = {**self.pin, "sha256": hashlib.sha256(raw).hexdigest()}
        with self.assertRaisesRegex(ReadoutError, "FINITE_F32"):
            read_f32_verified(pin, 2, classes=3)

    def test_waveform_weight_and_relative_paths_are_rejected_without_reading(self):
        for path in (str(self.path.with_name("audio.pcm")), str(self.path.with_name("model.kwph")),
                     str(self.path.with_name("checkpoint.pt")), "relative/logits.f32"):
            with self.subTest(path=path), mock.patch.object(Path, "read_bytes") as read:
                with self.assertRaisesRegex(ReadoutError, "LOGITS_F32_ONLY"):
                    read_f32_verified({**self.pin, "path": path}, 2, classes=3)
                read.assert_not_called()


if __name__ == "__main__":
    unittest.main()

