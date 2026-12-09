"""W4 proposal-only contracts: fixed LR, original /T CTC, zero neural work."""
import ast
from copy import deepcopy
import hashlib
import inspect
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from research.english_kws_v7.weak_phone import model as w2_model, protocol as w2_protocol, train as w2_train
from research.english_kws_v7.learning_rate import budget, protocol, train


class FakeLogits:
    ndim = 3
    def __init__(self, frames):
        self.shape = (1, frames, 26)
    def transpose(self, left, right):
        return self


class FakeRuntime:
    """Scalar-only stand-in; no actual Torch, neural model or CTC evaluation."""
    long = "FAKE_INT64"
    def __init__(self, scalar=12.0):
        self.scalar = scalar
        self.calls = []
        self.nn = SimpleNamespace(functional=SimpleNamespace(log_softmax=lambda value, dim: value, ctc_loss=self.ctc))
    def tensor(self, values, dtype):
        return list(values)
    def isfinite(self, value):
        return math.isfinite(value)
    def ctc(self, log_probs, targets, input_lengths, target_lengths, **kwargs):
        self.calls.append({"targets": targets, "input_lengths": input_lengths, "target_lengths": target_lengths, **kwargs})
        return [self.scalar]


class LearningRateContracts(unittest.TestCase):
    def test_original_frame_normalized_loss_is_reused_exactly(self):
        self.assertIs(train.acoustic.request_ctc_loss, w2_model.request_ctc_loss)
        for frames, length in ((19, 2), (40, 6), (142, 13)):
            runtime = FakeRuntime()
            actual = train.acoustic.request_ctc_loss(FakeLogits(frames), list(range(1, length + 1)), runtime)
            self.assertEqual(actual, 12.0 / frames)
            self.assertNotEqual(actual, 12.0 / length)
            self.assertEqual(runtime.calls[0]["blank"], 0)
            self.assertEqual(runtime.calls[0]["reduction"], "none")
            self.assertFalse(runtime.calls[0]["zero_infinity"])

    def test_nonempty_nonblank_feasibility_and_nonfinite_guards_remain(self):
        for targets in ([], [0], [26], [True], [1.0]):
            runtime = FakeRuntime()
            with self.assertRaises(ValueError):
                train.acoustic.request_ctc_loss(FakeLogits(19), targets, runtime)
            self.assertEqual(runtime.calls, [])
        runtime = FakeRuntime()
        with self.assertRaises(ValueError):
            train.acoustic.request_ctc_loss(FakeLogits(2), [1, 1], runtime)
        self.assertEqual(runtime.calls, [])
        with self.assertRaisesRegex(ValueError, "NO_SILENT_ZEROING"):
            train.acoustic.request_ctc_loss(FakeLogits(19), [1, 2], FakeRuntime(float("inf")))

    def test_defaults_change_only_identity_fixed_lr_and_reporting(self):
        candidate = deepcopy(protocol.DEFAULTS)
        candidate.pop("paired_control")
        reporting = candidate.pop("reporting")
        self.assertEqual(reporting["trace_rows_at_completion"], 2048)
        self.assertIn("request_ctc_per_frame", reporting["fields"])
        for key in ("additional_model_forwards", "additional_ctc_evaluations", "additional_optimizer_updates", "additional_rng_draws"):
            self.assertEqual(reporting[key], 0)
        self.assertEqual(candidate["training"]["optimizer"]["learning_rate"], 0.0012)
        candidate["schema"] = w2_protocol.DEFAULTS["schema"]
        candidate["arm"] = w2_protocol.DEFAULTS["arm"]
        candidate["training"]["optimizer"]["learning_rate"] = w2_protocol.DEFAULTS["training"]["optimizer"]["learning_rate"]
        self.assertEqual(candidate, w2_protocol.DEFAULTS)
        self.assertIsNot(protocol.DEFAULTS["training"], w2_protocol.DEFAULTS["training"])
        self.assertEqual(w2_protocol.DEFAULTS["training"]["optimizer"]["learning_rate"], 0.00012)

    def test_worker_uses_one_fixed_lr_and_original_loss_without_extra_forwards(self):
        tree = ast.parse(inspect.getsource(train.worker))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        optimizers = [node for node in calls if ast.unparse(node.func) == "torch.optim.AdamW"]
        self.assertEqual(len(optimizers), 1)
        self.assertEqual({item.arg: ast.literal_eval(item.value) for item in optimizers[0].keywords}, {"lr": 0.0012, "weight_decay": 0.001})
        self.assertEqual(sum(ast.unparse(node.func) == "acoustic.request_ctc_loss" for node in calls), 1)
        self.assertEqual(sum(ast.unparse(node.func) == "counts.forward" for node in calls), 2)
        self.assertEqual(sum(ast.unparse(node.func) == "optimizer.step" for node in calls), 1)
        self.assertEqual(sum(ast.unparse(node.func) == "network" for node in calls), 0)
        records = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "step_record" for target in node.targets)]
        self.assertEqual(len(records), 1)
        self.assertEqual([ast.literal_eval(key) for key in records[0].value.keys], protocol.DEFAULTS["reporting"]["fields"])
        allowed = {"int", "len", "float", "loss.detach", "request_loss.detach", "noise_loss.detach"}
        self.assertTrue({ast.unparse(node.func) for node in ast.walk(records[0]) if isinstance(node, ast.Call)} <= allowed)

    def test_new_entry_and_budget_keep_old_guard_separate(self):
        self.assertIsNot(train.run, w2_train.run)
        self.assertIsNot(protocol.validate, w2_protocol.validate)
        self.assertIs(train.Counts, w2_train.Counts)
        self.assertIs(train.native_parity, w2_train.native_parity)
        self.assertIs(train.acoustic, w2_model)
        self.assertEqual(budget.ARM, "W4-frame-ctc-lr10-native-request-v1")
        self.assertEqual(protocol.DEFAULTS["training"]["seeds"], {"MERO": 76001, "VOSEN": 76002})
        self.assertNotIn("request_normalized", inspect.getsource(train))
        self.assertNotIn("request_normalized", inspect.getsource(protocol))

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

    def test_pairing_rejects_u_loss_other_lr_and_changes_to_data_or_updates(self):
        reference, candidate = self.pairing_fixture()
        with patch.object(protocol, "read_pin", return_value=reference):
            protocol.validate_pairing(candidate)
            for key in ("train_dataset", "vocabulary", "runtime", "native_runner", "decoder"):
                changed = deepcopy(candidate)
                changed[key] = {"CHANGED": True}
                with self.assertRaisesRegex(ValueError, "PAIRED_FIELD_CHANGED"):
                    protocol.validate_pairing(changed)
            for kind in ("u_loss", "other_lr", "extra_update", "noise_seed"):
                changed = deepcopy(candidate)
                if kind == "u_loss":
                    changed["training"]["loss"]["expression"] = changed["training"]["loss"]["expression"].replace("/speech_frames", "/target_units")
                elif kind == "other_lr":
                    changed["training"]["optimizer"]["learning_rate"] = 0.012
                elif kind == "extra_update":
                    changed["training"]["updates_per_fit"] += 1
                else:
                    changed["training"]["procedural_noise"]["seed_bases"]["MERO"] += 1
                with self.assertRaisesRegex(ValueError, "ONLY_FIXED_LEARNING_RATE"):
                    protocol.validate_pairing(changed)

    def test_frozen_w2_and_w3_sources_are_byte_identical(self):
        expected = {
            "weak_phone/format.py": "50efb699a6dfef2721847f0ce6f0074089c6929c54ab18152b146e121b27c8b9",
            "weak_phone/model.py": "57f5ead09cc19aea707ea6c4fa9719b7aa4611eab7f8fa397b61f02a53e1fdda",
            "weak_phone/decoder.py": "868e74cc80dec4047ee2ca275dc87a1a27c92a877558847a6537aff63759d388",
            "weak_phone/protocol.py": "0af68bf19d8407e882a6b692a95d0cee3a8eb8980f06034d28dab5d5b2644d6e",
            "weak_phone/train.py": "fad7c3d568d0319a9d905caf1b25d68ab4d297674968e1a986ce0df23ebf0618",
            "request_normalized/loss.py": "fa4444ee146ffd217fb1944e9d2a8a1e573bae75f5724ed44eb41e86d6e794fa",
            "request_normalized/protocol.py": "feb709d6055f6b9f4c59b2ee7a0e000a1ef07a17f5ea6d415a36d656132cf408",
            "request_normalized/train.py": "83615c51a11bda8176fb7654ba53db318a7c6d9bb559e9876655b0c8b65ba846",
        }
        folder = REPO / "research/english_kws_v7"
        for name, digest in expected.items():
            self.assertEqual(hashlib.sha256((folder / name).read_bytes()).hexdigest(), digest)

    def test_no_neural_runtime_imported(self):
        self.assertTrue(all(name not in sys.modules for name in ("numpy", "torch", "onnxruntime", "transformers")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
