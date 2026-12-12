"""Constructed-logit tests: no audio, model loading or observer inference."""
from pathlib import Path
import hashlib
import itertools
import json
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "research/english_kws_v7/exploration"))
import kws_e1_frozen_rule_diagnostic as diagnostic
import common
import source_evidence


def fixture():
    symbols = sorted(set("".join(source_evidence.PHONES.values())))
    vocab = {f"<blank-{i}>": i for i in range(4)}
    vocab.update({symbol: i + 4 for i, symbol in enumerate(symbols)})
    rules = {
        "schema": "kws-exploration-acoustic-rule-v1",
        "evaluator_sha256": {
            name: common.digest((source_evidence.HERE / name).read_bytes())
            for name in ("source_evidence.py", "common.py")
        },
        "phones": source_evidence.PHONES,
        "asr_use": "diagnostic_only",
        "human_gold": False,
        "promotion_allowed": False,
        "observer_model_identity_sha256": {name: (str(i + 1) * 64) for i, name in enumerate(common.PROVIDERS)},
        "vocab_sha256": "a" * 64,
        "thresholds": {
            "min_logp_per_frame": -1.0,
            "min_margin_per_frame": 0.015,
            "min_phone_posterior": 0.55,
            "min_phone_frames": 2,
        },
        "open_phones": {
            "OPEN_HEY": ["heɪb"],
            "OPEN_PLAIN": ["heɪs"],
            "HEY": ["heɪ"],
            "PARTIAL": ["heɪm"],
        },
    }
    return vocab, rules


def logits_for(text, vocab, repeats=2, sharp=True):
    frames = []
    for symbol in text:
        for _ in range(repeats):
            row = np.full(len(vocab), -10.0 if sharp else 0.0, dtype=np.float32)
            row[vocab[symbol]] = 8.0 if sharp else 0.1
            frames.append(row)
    return np.stack(frames)


class FrozenRuleDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.vocab, self.rules = fixture()

    def test_diagnostic_preserves_frozen_positive_decision(self):
        text = source_evidence.PHONES["MERO"]
        logits = logits_for(text, self.vocab)
        frozen = source_evidence.classify_logits(logits, self.vocab, self.rules)
        result = diagnostic.diagnose_logits(logits, self.vocab, self.rules)
        self.assertEqual(result["decision"], frozen["decision"])
        self.assertEqual(result["condition_id"], "MERO")
        self.assertTrue(all(result["gates"].values()))
        self.assertEqual(result["failure_reasons"], [])
        self.assertFalse(result["source_qualification"])
        self.assertFalse(result["promotion_allowed"])

    def test_short_greedy_phone_runs_are_reported_not_relabelled(self):
        text = source_evidence.PHONES["MERO"]
        logits = logits_for(text, self.vocab, repeats=1)
        result = diagnostic.diagnose_logits(logits, self.vocab, self.rules)
        self.assertIn("minimum_phone_frames", result["failure_reasons"])
        self.assertEqual(result["decision"], source_evidence.classify_logits(
            logits, self.vocab, self.rules)["decision"])
        self.assertEqual(result["minimum_phone_frames"], 1)

    def test_low_frame_posterior_is_reported_without_threshold_search(self):
        text = source_evidence.PHONES["VOSEN"]
        logits = logits_for(text, self.vocab, sharp=False)
        result = diagnostic.diagnose_logits(logits, self.vocab, self.rules)
        self.assertIn("minimum_phone_posterior", result["failure_reasons"])
        self.assertEqual(result["decision"], source_evidence.classify_logits(
            logits, self.vocab, self.rules)["decision"])
        self.assertEqual(result["speech_evidence_status"]["MERO"], "UNKNOWN")
        self.assertEqual(result["speech_evidence_status"]["VOSEN"], "UNKNOWN")

    def test_ctc_forward_backward_matches_frozen_exact_sequence_mass(self):
        labels = ["", "", "", "", "a", "b"]
        rng = np.random.default_rng(17)
        logits = rng.normal(size=(7, len(labels))).astype(np.float64)
        log_probs = logits - logsumexp(
            logits, axis=1, keepdims=True)
        result = diagnostic.ctc_alignment_occupancy(log_probs, labels, "ab")
        exact = source_evidence.exact_logp(log_probs, labels, "ab")
        self.assertAlmostEqual(result["conditional_target_log_mass"], exact, places=10)
        self.assertAlmostEqual(
            result["expected_nonblank_frames"] + result["expected_blank_frames"],
            len(log_probs), places=7)

    def test_ctc_expected_occupancy_can_exceed_greedy_run_length(self):
        labels = ["", "", "", "", "a", "b"]
        logits = np.full((3, len(labels)), -10.0, dtype=np.float64)
        logits[0, 4], logits[1, 4], logits[1, 0], logits[2, 5] = 5.0, 1.0, 1.2, 5.0
        path = logits.argmax(axis=1)
        self.assertEqual(path.tolist(), [4, 0, 5])
        log_probs = logits - __import__("scipy").special.logsumexp(
            logits, axis=1, keepdims=True)
        result = diagnostic.ctc_alignment_occupancy(log_probs, labels, "ab")
        a_rows = [row for row in result["expected_token_occupancy"] if row["token"] == "a"]
        self.assertEqual(len(a_rows), 1)
        self.assertGreater(a_rows[0]["expected_frames"], 1.3)
        self.assertEqual(
            result["interpretation"],
            "CTC conditional alignment occupancy; not physical phone duration")

    def test_ctc_occupancy_matches_bruteforce_all_paths(self):
        labels = ["", "", "", "", "a", "b"]
        rng = np.random.default_rng(29)
        logits = rng.normal(size=(4, len(labels))).astype(np.float64)
        log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
        result = diagnostic.ctc_alignment_occupancy(log_probs, labels, "ab")

        total = 0.0
        weighted = {"a": 0.0, "b": 0.0}
        for path in itertools.product(range(len(labels)), repeat=len(log_probs)):
            collapsed = []
            previous = None
            for token_id in path:
                symbol = labels[token_id]
                if not symbol:
                    previous = None
                else:
                    if token_id != previous:
                        collapsed.append(symbol)
                    previous = token_id
            if "".join(collapsed) != "ab":
                continue
            weight = float(np.exp(sum(log_probs[t, token_id]
                                      for t, token_id in enumerate(path))))
            total += weight
            for token_id in path:
                if labels[token_id]:
                    weighted[labels[token_id]] += weight

        self.assertGreater(total, 0.0)
        self.assertAlmostEqual(result["conditional_target_log_mass"], np.log(total), places=10)
        actual = {row["token"]: row["expected_frames"]
                  for row in result["expected_token_occupancy"]}
        for token in ("a", "b"):
            self.assertAlmostEqual(actual[token], weighted[token] / total, places=10)

    def test_ctc_alignment_rejects_unreachable_target(self):
        labels = ["", "", "", "", "a", "b"]
        logits = np.full((2, len(labels)), -10.0, dtype=np.float64)
        log_probs = logits - __import__("scipy").special.logsumexp(
            logits, axis=1, keepdims=True)
        with self.assertRaisesRegex(ValueError, "TARGET_HAS_NO_CTC_ALIGNMENT"):
            diagnostic.ctc_alignment_occupancy(log_probs, labels, "abx")

    def test_unregistered_greedy_sequence_is_unknown(self):
        logits = np.full((8, len(self.vocab)), -10.0, dtype=np.float32)
        logits[:, 0] = 10.0
        result = diagnostic.diagnose_logits(logits, self.vocab, self.rules)
        self.assertFalse(result["gates"]["registered_greedy_sequence"])
        self.assertIsNone(result["decision"])
        self.assertEqual(result["encoder_evidence_count"], 1)

    def test_requested_target_alignment_is_available_when_greedy_path_is_blank(self):
        logits = np.full((12, len(self.vocab)), -10.0, dtype=np.float32)
        logits[:, 0] = 10.0
        result = diagnostic.diagnose_logits(
            logits, self.vocab, self.rules, requested_condition="MERO")
        self.assertIsNone(result["decision"])
        self.assertIsNone(result["condition_id"])
        self.assertEqual(result["analysis_condition_id"], "MERO")
        self.assertIsNotNone(result["analysis_target_logp_per_frame"])
        self.assertIsNotNone(result["analysis_target_margin_per_frame"])
        self.assertIsNotNone(result["ctc_alignment_occupancy"])
        self.assertFalse(result["training_authority"])
        self.assertFalse(result["promotion_allowed"])

    def test_requested_condition_must_be_registered(self):
        with self.assertRaisesRegex(ValueError, "REGISTERED_REQUESTED_CONDITION"):
            diagnostic.diagnose_logits(
                logits_for(source_evidence.PHONES["MERO"], self.vocab),
                self.vocab, self.rules, requested_condition="UNKNOWN")

    def test_registered_open_condition_can_be_aligned_without_changing_decision(self):
        logits = np.full((12, len(self.vocab)), -10.0, dtype=np.float32)
        logits[:, 0] = 10.0
        result = diagnostic.diagnose_logits(
            logits, self.vocab, self.rules, requested_condition="OPEN_HEY")
        self.assertIsNone(result["decision"])
        self.assertIsNone(result["condition_id"])
        self.assertEqual(result["analysis_condition_id"], "OPEN_HEY")
        self.assertEqual(len(result["analysis_targets"]), 1)
        self.assertEqual(result["analysis_targets"][0]["target_phones"], "heɪb")
        self.assertIsNotNone(result["analysis_targets"][0]["ctc_alignment_occupancy"])
        self.assertFalse(result["training_authority"])
        self.assertFalse(result["promotion_allowed"])

    def test_open_condition_variants_are_reported_separately(self):
        self.rules["open_phones"]["OPEN_HEY"].append("heɪz")
        logits = np.full((12, len(self.vocab)), -10.0, dtype=np.float32)
        logits[:, 0] = 10.0
        result = diagnostic.diagnose_logits(
            logits, self.vocab, self.rules, requested_condition="OPEN_HEY")
        self.assertEqual(
            [row["target_phones"] for row in result["analysis_targets"]],
            ["heɪb", "heɪz"])
        self.assertIsNone(result["analysis_target_logp_per_frame"])
        self.assertIsNone(result["analysis_target_margin_per_frame"])
        self.assertIsNone(result["ctc_alignment_occupancy"])

    def test_unrepresentable_open_variant_is_retained_without_aborting_row(self):
        self.rules["open_phones"]["OPEN_HEY"].append("xylophone")
        logits = np.full((12, len(self.vocab)), -10.0, dtype=np.float32)
        logits[:, 0] = 10.0
        result = diagnostic.diagnose_logits(
            logits, self.vocab, self.rules, requested_condition="OPEN_HEY")
        unreachable = [
            row for row in result["analysis_targets"]
            if row["target_phones"] == "xylophone"
        ]
        self.assertEqual(len(unreachable), 1)
        self.assertEqual(unreachable[0]["alignment_status"], "no_legal_ctc_alignment")
        self.assertIsNone(unreachable[0]["target_logp_per_frame"])
        self.assertIsNone(unreachable[0]["ctc_alignment_occupancy"])
        self.assertIsNone(result["decision"])
        self.assertFalse(result["training_authority"])

    def test_nonfinite_logits_fail_closed(self):
        logits = logits_for(source_evidence.PHONES["MERO"], self.vocab)
        logits[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "FINITE_TWO_DIMENSIONAL_LOGITS"):
            diagnostic.diagnose_logits(logits, self.vocab, self.rules)

    def _cli_fixture(self, root):
        vocab_path = root / "vocab.json"
        rules_path = root / "rules.json"
        logits_path = root / "logits.f32"
        output_path = root / "diagnostic.json"
        vocab_raw = json.dumps(self.vocab, sort_keys=True, ensure_ascii=False).encode()
        self.rules["vocab_sha256"] = hashlib.sha256(vocab_raw).hexdigest()
        rules_raw = json.dumps(self.rules, sort_keys=True, ensure_ascii=False).encode()
        logits = logits_for(source_evidence.PHONES["MERO"], self.vocab)
        logits_raw = logits.astype("<f4", copy=False).tobytes()
        vocab_path.write_bytes(vocab_raw)
        rules_path.write_bytes(rules_raw)
        logits_path.write_bytes(logits_raw)
        argv = [
            "kws_e1_frozen_rule_diagnostic.py",
            "--logits", str(logits_path),
            "--logits-sha256", hashlib.sha256(logits_raw).hexdigest(),
            "--rules-sha256", hashlib.sha256(rules_raw).hexdigest(),
            "--frames", str(len(logits)),
            "--vocab", str(vocab_path),
            "--rules", str(rules_path),
            "--output", str(output_path),
        ]
        return argv, output_path

    def test_cli_verifies_all_input_hashes_and_writes_once(self):
        with tempfile.TemporaryDirectory() as directory:
            argv, output = self._cli_fixture(Path(directory))
            with mock.patch.object(sys, "argv", argv):
                diagnostic.main()
            result = json.loads(output.read_bytes())
            self.assertEqual(result["decision"], "MERO")
            self.assertTrue(result["diagnostic_only"])
            with mock.patch.object(sys, "argv", argv):
                with self.assertRaises(FileExistsError):
                    diagnostic.main()

    def test_cli_rejects_changed_frozen_rules_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            argv, output = self._cli_fixture(Path(directory))
            argv[argv.index("--rules-sha256") + 1] = "f" * 64
            with mock.patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(ValueError, "RULES_SHA256_MISMATCH"):
                    diagnostic.main()
            self.assertFalse(output.exists())

    def test_rule_tamper_is_rejected(self):
        rules = dict(self.rules)
        rules["thresholds"] = dict(self.rules["thresholds"])
        rules["thresholds"]["min_phone_posterior"] = 0.1
        with self.assertRaisesRegex(ValueError, "CONSERVATIVE_EVIDENCE_THRESHOLDS"):
            diagnostic.diagnose_logits(logits_for(source_evidence.PHONES["MERO"], self.vocab),
                                       self.vocab, rules)


if __name__ == "__main__":
    unittest.main()
