"""W3 proposal-only contracts: fake arithmetic/runtime, zero neural work."""
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from research.english_kws_v7.weak_phone import model as w2_model, protocol as w2_protocol, train as w2_train
from research.english_kws_v7.request_normalized import budget, loss, protocol, train


class FakeLogits:
    ndim = 3
    def __init__(self, frames):
        self.shape = (1, frames, 26)
    def transpose(self, left, right):
        return self


class FakeRuntime:
    """A scalar stub, never a Torch import, neural object or real CTC call."""
    long = "FAKE_INT64"
    def __init__(self, scalar=12.0):
        self.calls = []
        self.scalar = scalar
        self.nn = SimpleNamespace(functional=SimpleNamespace(log_softmax=lambda value, dim: value, ctc_loss=self.ctc))
    def tensor(self, values, dtype):
        return list(values)
    def isfinite(self, value):
        return math.isfinite(value)
    def ctc(self, log_probs, targets, input_lengths, target_lengths, **kwargs):
        self.calls.append({"targets": targets, "input_lengths": input_lengths, "target_lengths": target_lengths, **kwargs})
        return [self.scalar]


class RequestNormalizedContracts(unittest.TestCase):
    def test_actual_loss_uses_u_not_t_and_other_ctc_options_are_same(self):
        for frames, length in ((19, 2), (40, 6), (142, 13)):
            targets = list(range(1, length + 1))
            old_runtime, new_runtime = FakeRuntime(), FakeRuntime()
            old = w2_model.request_ctc_loss(FakeLogits(frames), targets, old_runtime)
            new = loss.request_ctc_loss(FakeLogits(frames), targets, new_runtime)
            self.assertEqual(old, 12.0 / frames)
            self.assertEqual(new, 12.0 / length)
            self.assertEqual(old_runtime.calls, new_runtime.calls)
            self.assertEqual(new_runtime.calls[0]["blank"], 0)
            self.assertFalse(new_runtime.calls[0]["zero_infinity"])
            self.assertEqual(new_runtime.calls[0]["reduction"], "none")

    def test_nonempty_nonblank_feasibility_and_nonfinite_guards_remain(self):
        for target in ([], [0], [26], [True], [1.0]):
            runtime = FakeRuntime()
            with self.assertRaises(ValueError):
                loss.request_ctc_loss(FakeLogits(19), target, runtime)
            self.assertEqual(runtime.calls, [])
        runtime = FakeRuntime()
        with self.assertRaises(ValueError):
            loss.request_ctc_loss(FakeLogits(2), [1, 1], runtime)
        self.assertEqual(runtime.calls, [])
        with self.assertRaisesRegex(ValueError, "NO_SILENT_ZEROING"):
            loss.request_ctc_loss(FakeLogits(19), [1, 2], FakeRuntime(float("inf")))

    def test_defaults_change_only_identity_and_ctc_denominator(self):
        candidate = deepcopy(protocol.DEFAULTS)
        candidate.pop("paired_control")
        reporting = candidate.pop("reporting")
        self.assertEqual(reporting["trace_rows_at_completion"], 2048)
        for key in ("additional_model_forwards", "additional_ctc_evaluations", "additional_optimizer_updates", "additional_rng_draws"):
            self.assertEqual(reporting[key], 0)
        candidate["schema"] = w2_protocol.DEFAULTS["schema"]
        candidate["arm"] = w2_protocol.DEFAULTS["arm"]
        candidate["training"]["loss"]["expression"] = w2_protocol.DEFAULTS["training"]["loss"]["expression"]
        self.assertEqual(candidate, w2_protocol.DEFAULTS)
        self.assertIsNot(protocol.DEFAULTS["training"], w2_protocol.DEFAULTS["training"])
        self.assertIn("/speech_frames", w2_protocol.DEFAULTS["training"]["loss"]["expression"])
        self.assertIn("/target_units", protocol.DEFAULTS["training"]["loss"]["expression"])

    def test_new_run_guard_and_budget_no_old_entry_reuse(self):
        self.assertIsNot(train.run, w2_train.run)
        self.assertIsNot(protocol.validate, w2_protocol.validate)
        self.assertIs(train.Counts, w2_train.Counts)
        self.assertIs(train.native_parity, w2_train.native_parity)
        self.assertIs(train.acoustic, w2_model)
        self.assertEqual(budget.ARM, "W3-target-normalized-native-request-ctc-v1")
        self.assertEqual(protocol.DEFAULTS["training"]["seeds"], {"MERO": 76001, "VOSEN": 76002})

    def pairing_fixture(self):
        reference = deepcopy(w2_protocol.DEFAULTS)
        for key in ("train_dataset", "vocabulary", "original_corpus", "source_request_audit", "runtime", "native_runner"):
            reference[key] = {"TEST_ONLY": key}
        reference["train_root"] = "/TEST_ONLY_NO_DATA"
        reference["implementation"] = []
        candidate = deepcopy(reference)
        candidate.update(deepcopy(protocol.DEFAULTS))
        candidate["paired_w2_protocol"] = {"sha256": protocol.PAIRING_REFERENCE_SHA}
        return reference, candidate

    def test_pairing_rejects_changed_data_runtime_sampling_or_hyperparameters(self):
        reference, candidate = self.pairing_fixture()
        with patch.object(protocol, "read_pin", return_value=reference):
            protocol.validate_pairing(candidate)
            for key in ("train_dataset", "vocabulary", "runtime", "native_runner", "decoder"):
                changed = deepcopy(candidate)
                changed[key] = {"CHANGED": True}
                with self.assertRaisesRegex(ValueError, "PAIRED_FIELD_CHANGED"):
                    protocol.validate_pairing(changed)
            changed = deepcopy(candidate)
            changed["training"]["optimizer"]["learning_rate"] *= 2
            with self.assertRaisesRegex(ValueError, "ONLY_CTC_NORMALIZATION"):
                protocol.validate_pairing(changed)

    def test_frozen_w2_files_remain_byte_identical(self):
        expected = {
            "format.py": "50efb699a6dfef2721847f0ce6f0074089c6929c54ab18152b146e121b27c8b9",
            "model.py": "57f5ead09cc19aea707ea6c4fa9719b7aa4611eab7f8fa397b61f02a53e1fdda",
            "decoder.py": "868e74cc80dec4047ee2ca275dc87a1a27c92a877558847a6537aff63759d388",
            "protocol.py": "0af68bf19d8407e882a6b692a95d0cee3a8eb8980f06034d28dab5d5b2644d6e",
            "train.py": "fad7c3d568d0319a9d905caf1b25d68ab4d297674968e1a986ce0df23ebf0618",
        }
        folder = REPO / "research/english_kws_v7/weak_phone"
        for name, expected_sha in expected.items():
            self.assertEqual(hashlib.sha256((folder / name).read_bytes()).hexdigest(), expected_sha)

    def test_no_neural_runtime_imported(self):
        self.assertTrue(all(name not in sys.modules for name in ("torch", "onnxruntime", "transformers")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
