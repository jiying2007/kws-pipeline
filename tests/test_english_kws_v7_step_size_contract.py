"""W5/W6 contracts: metadata, fake scalar CTC and a fake optimizer only."""
import ast
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import inspect
import io
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from research.english_kws_v7.learning_rate import protocol as w4_protocol, train as w4_train
from research.english_kws_v7.weak_phone import model as original_model
from research.english_kws_v7.step_size import budget, protocol, train


class FakeLogits:
    ndim = 3
    def __init__(self, frames): self.shape = (1, frames, 26)
    def transpose(self, left, right): return self


class FakeRuntime:
    long = "FAKE_INT64"
    def __init__(self):
        self.calls = []
        self.nn = SimpleNamespace(functional=SimpleNamespace(log_softmax=lambda value, dim: value, ctc_loss=self.ctc))
    def tensor(self, value, dtype): return list(value)
    def isfinite(self, value): return math.isfinite(value)
    def ctc(self, logits, targets, input_lengths, target_lengths, **kwargs):
        self.calls.append({"targets": targets, "input_lengths": input_lengths, "target_lengths": target_lengths, **kwargs})
        return [12.0]


def fixture_sources():
    return {f"toy-source-{source:02d}": [{"row_id": f"toy-{source:02d}-{index:02d}",
             "source_id": f"toy-source-{source:02d}", "pcm_samples": 832, "target_ids": [5, 3]}
             for index in range(12)] for source in range(8)}


def fixture_trace(contrast, candidate, sources, protocol_sha="a" * 64):
    records, order = [], sorted(sources)
    for step in range(1, 2049):
        source = order[(step - 1) % 8]
        row = sources[source][((step - 1) // 8) % 12]
        request, noise = 1.0 + step / 2048.0, 0.25
        records.append({"step": step, "row_id": row["row_id"], "source_id": source,
                        "speech_frames": 3, "target_units": 2, "loss": 0.5 * (request + 0.35 * noise),
                        "request_ctc_per_frame": request, "procedural_noise_blank": noise,
                        "learning_rate": protocol.learning_rate_for_update(contrast, step),
                        "noise_seed": protocol.DEFAULTS["training"]["procedural_noise"]["seed_bases"][candidate] + step})
    return {"schema": "kws-step-size-training-trace-v1", "arm": protocol.ARMS[contrast], "contrast": contrast,
            "candidate": candidate, "training_protocol_sha256": protocol_sha, "selected_step": 2048,
            "speech_evidence_status": "UNKNOWN", "speech_binary_negative_labels": 0,
            "ctc_exclusive_phone_gradients_and_latent_blank_alignment_disclosed": True,
            "reporting": deepcopy(protocol.DEFAULTS["reporting"]), "counts": train.expected_complete_counts(), "rows": records}


def change_request_loss(record, value):
    record["request_ctc_per_frame"] = value
    record["loss"] = 0.5 * (value + 0.35 * record["procedural_noise_blank"])


class StepSizeContracts(unittest.TestCase):
    def test_exact_schedules_cover_only_2048_updates(self):
        w5 = [protocol.learning_rate_for_update("W5", step) for step in range(1, 2049)]
        w6 = [protocol.learning_rate_for_update("W6", step) for step in range(1, 2049)]
        self.assertEqual(w5, [0.0036] * 2048)
        self.assertEqual(w6, [0.0036] * 1536 + [0.00036] * 512)
        for contrast, step in (("W4", 1), ("W5", 0), ("W6", 2049), ("W6", True), ("W5", 1.0)):
            with self.assertRaises(ValueError): protocol.learning_rate_for_update(contrast, step)

    def test_existing_optimizer_receives_exact_boundary_rate(self):
        optimizer = SimpleNamespace(param_groups=[{"lr": 99.0}])
        for step, expected in ((1, 0.0036), (1536, 0.0036), (1537, 0.00036), (2048, 0.00036)):
            self.assertEqual(train.set_learning_rate(optimizer, "W6", step), expected)
            self.assertEqual(optimizer.param_groups, [{"lr": expected}])
        with self.assertRaisesRegex(ValueError, "ONE_UNCHANGED"):
            train.set_learning_rate(SimpleNamespace(param_groups=[{}, {}]), "W5", 1)

    def test_default_recipe_keeps_original_frame_ctc_and_all_other_training_controls(self):
        candidate = deepcopy(protocol.DEFAULTS)
        for key in ("contrasts", "paired_implementation_check", "contrast_pack_binding"):
            candidate.pop(key)
        for key in ("schema", "arm", "paired_control", "reporting"):
            candidate[key] = deepcopy(w4_protocol.DEFAULTS[key])
        candidate["training"]["max_fits"] = 2
        candidate["training"]["optimizer"]["learning_rate"] = 0.0012
        self.assertEqual(candidate, w4_protocol.DEFAULTS)
        self.assertIsNot(protocol.DEFAULTS["training"], w4_protocol.DEFAULTS["training"])
        self.assertIn("/speech_frames", protocol.DEFAULTS["training"]["loss"]["expression"])
        self.assertEqual(protocol.DEFAULTS["training"]["seeds"], {"MERO": 76001, "VOSEN": 76002})
        self.assertEqual(protocol.DEFAULTS["training"]["updates_per_fit"], 2048)
        self.assertFalse(protocol.DEFAULTS["contrast_pack_binding"]["same_candidate_W5_W6_distinguished_by_header_alone"])

    def test_actual_loss_is_original_t_normalization(self):
        self.assertIs(train.acoustic.request_ctc_loss, original_model.request_ctc_loss)
        runtime = FakeRuntime()
        self.assertEqual(train.acoustic.request_ctc_loss(FakeLogits(40), [1, 2, 3, 4, 5, 6], runtime), 12.0 / 40)
        self.assertEqual(runtime.calls[0]["reduction"], "none")
        self.assertFalse(runtime.calls[0]["zero_infinity"])
        self.assertEqual(runtime.calls[0]["blank"], 0)

    def test_worker_updates_lr_without_additional_model_or_random_calls(self):
        tree = ast.parse(inspect.getsource(train.worker))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        for name, expected in (("counts.initialize", 1), ("counts.forward", 2), ("optimizer.step", 1),
                               ("set_learning_rate", 1), ("acoustic.request_ctc_loss", 1),
                               ("np.random.default_rng", 1), ("torch.manual_seed", 1), ("network", 0)):
            self.assertEqual(sum(ast.unparse(call.func) == name for call in calls), expected, name)
        optimizer = next(call for call in calls if ast.unparse(call.func) == "torch.optim.AdamW")
        self.assertEqual({arg.arg: ast.unparse(arg.value) for arg in optimizer.keywords},
                         {"lr": "p.learning_rate_for_update(contrast, 1)", "weight_decay": "0.001"})
        recorded = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == "step_record" for target in node.targets))
        self.assertEqual([ast.literal_eval(key) for key in recorded.value.keys], protocol.DEFAULTS["reporting"]["fields"])
        allowed = {"int", "len", "float", "loss.detach", "request_loss.detach", "noise_loss.detach"}
        self.assertTrue({ast.unparse(call.func) for call in ast.walk(recorded) if isinstance(call, ast.Call)} <= allowed)

    def test_complete_paired_prefix_and_first_divergent_update_semantics(self):
        sources = fixture_sources()
        w5 = fixture_trace("W5", "MERO", sources)
        w6 = fixture_trace("W6", "MERO", sources)
        # A different post-update-1537 model can first change pre-update loss1538.
        change_request_loss(w6["rows"][1537], 0.123)
        result = train.compare_prefix_traces(w5, w6, "MERO", "a" * 64, sources)
        self.assertTrue(result["paired_prefix_passed"])
        self.assertTrue(result["first_1536_records_exact"])
        self.assertTrue(result["step_1537_preupdate_loss_and_identity_equal_except_lr"])
        self.assertEqual(result["step_1537_actual_learning_rates"], {"W5": 0.0036, "W6": 0.00036})
        self.assertEqual(result["earliest_possible_preupdate_loss_difference_step"], 1538)

    def test_prefix_mismatch_is_not_averaged_away_or_used_to_retry(self):
        sources = fixture_sources()
        for changed_index in (0, 1535, 1536):
            w5 = fixture_trace("W5", "VOSEN", sources)
            w6 = fixture_trace("W6", "VOSEN", sources)
            change_request_loss(w6["rows"][changed_index], 123.0)
            result = train.compare_prefix_traces(w5, w6, "VOSEN", "a" * 64, sources)
            self.assertFalse(result["paired_prefix_passed"])
            if changed_index < 1536:
                self.assertEqual(result["prefix_differences"][0]["step"], changed_index + 1)
            else:
                self.assertFalse(result["step_1537_preupdate_loss_and_identity_equal_except_lr"])

    def test_trace_requires_full_schedule_counts_seed_and_finite_scalars(self):
        sources = fixture_sources()
        for mutation in (lambda trace: trace["rows"].pop(),
                         lambda trace: trace["rows"][1535].update(learning_rate=0.00036),
                         lambda trace: trace["rows"][1536].update(learning_rate=0.0036),
                         lambda trace: trace["rows"][2047].update(noise_seed=1),
                         lambda trace: trace["rows"][2].update(loss=float("nan")),
                         lambda trace: trace["counts"].update(optimizer_updates_returned=2047)):
            value = fixture_trace("W6", "MERO", sources); mutation(value)
            with self.assertRaises(ValueError): train.validate_saved_trace(value, "W6", "MERO", "a" * 64, sources)

    def test_pairing_field_drift_is_rejected_without_old_guard(self):
        reference = deepcopy(w4_protocol.DEFAULTS)
        for key in ("train_dataset", "vocabulary", "original_corpus", "source_request_audit", "runtime", "native_runner"):
            reference[key] = {"TEST_ONLY": key}
        reference["train_root"] = "/TEST_ONLY_NO_AUDIO"
        reference["implementation"] = []
        reference["paired_w2_protocol"] = {"sha256": protocol.SHARED_REFERENCE_SHA}
        candidate = deepcopy(reference); candidate.update(deepcopy(protocol.DEFAULTS))
        candidate["paired_w4_protocol"] = {"sha256": protocol.PAIRING_REFERENCE_SHA}
        def reads(item):
            return {"implementation": []} if item["sha256"] == protocol.SHARED_REFERENCE_SHA else reference
        with patch.object(protocol, "read_pin", side_effect=reads):
            protocol.validate_pairing(candidate)
            for field in ("train_dataset", "decoder", "runtime", "native_runner"):
                changed = deepcopy(candidate); changed[field] = {"CHANGED": True}
                with self.assertRaisesRegex(ValueError, "PAIRED_FIELD_CHANGED"): protocol.validate_pairing(changed)
            for change in ("u_loss", "steps", "noise_seed"):
                changed = deepcopy(candidate)
                if change == "u_loss":
                    changed["training"]["loss"]["expression"] = changed["training"]["loss"]["expression"].replace("/speech_frames", "/target_units")
                elif change == "steps": changed["training"]["updates_per_fit"] += 1
                else: changed["training"]["procedural_noise"]["seed_bases"]["MERO"] += 1
                with self.assertRaisesRegex(ValueError, "ONLY_PREDECLARED"): protocol.validate_pairing(changed)
        self.assertIsNot(protocol.validate, w4_protocol.validate)
        self.assertIsNot(train.run, w4_train.run)
        self.assertEqual(budget.ARMS, protocol.ARMS)

    def test_new_validator_rejects_schedule_changes_before_any_admission(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "toy.json"; path.write_text("{}")
            for mutation in (lambda value: value["contrasts"]["W6"]["learning_rate_segments"][0].update(last_update=1535),
                             lambda value: value["contrasts"]["W5"]["learning_rate_segments"][0].update(lr=0.006),
                             lambda value: value["contrasts"]["W6"].update(not_conditional_on_w5_results=False)):
                candidate = deepcopy(protocol.DEFAULTS); mutation(candidate)
                with patch.object(protocol, "read_pin", return_value=candidate):
                    with self.assertRaisesRegex(ValueError, "FROZEN_STEP_SIZE_STUDY_SPEC:contrasts"):
                        protocol.validate(path, "0" * 64)

    def test_metadata_prefix_cli_binds_contrast_and_does_not_open_pack(self):
        sources = fixture_sources()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); protocol_path = root / "protocol.json"; protocol_path.write_text("{}")
            protocol_sha = "a" * 64
            candidate = deepcopy(protocol.DEFAULTS)
            candidate["study_plan"] = {"TEST_ONLY": True}
            candidate["output_directories"] = {contrast: {name: str(root / contrast / name) for name in protocol.CANDIDATES} for contrast in protocol.ARMS}
            manifests = {}
            for contrast in protocol.ARMS:
                for name, candidate_id in protocol.CANDIDATES.items():
                    folder = Path(candidate["output_directories"][contrast][name]); folder.mkdir(parents=True)
                    trace_path = folder / "TRAINING_TRACE.json"
                    trace_path.write_bytes(protocol.canonical(fixture_trace(contrast, name, sources)))
                    reserve_path = folder / "reservation.json"
                    reserve_path.write_bytes(protocol.canonical({"arm": protocol.ARMS[contrast], "contrast": contrast,
                        "candidate": name, "training_protocol_sha256": protocol_sha, "output": str(folder)}))
                    manifest = {"schema": "kws-step-size-model-v1", "arm": protocol.ARMS[contrast], "contrast": contrast,
                        "candidate": name, "candidate_id": candidate_id, "training_protocol_sha256": protocol_sha,
                        "selected_step": 2048, "seed": candidate["training"]["seeds"][name], "counts": train.expected_complete_counts(),
                        "contrast_pack_binding": candidate["contrast_pack_binding"], "training_trace": protocol.pin(trace_path),
                        "pack": {"path": str(folder / "candidate.kwph"), "bytes": 225640, "sha256": "0" * 64},
                        "fit_reservation": protocol.pin(reserve_path)}
                    manifest_path = folder / "MODEL_MANIFEST.json"; manifest_path.write_bytes(protocol.canonical(manifest))
                    (folder / "RETURNED.json").write_bytes(protocol.canonical({"status": "STEP_SIZE_MODEL_EXPORTED_NOT_QUALIFIED",
                        "parity_passed": True, "model_manifest": protocol.pin(manifest_path)}))
                    manifests[(contrast, name)] = (manifest_path, manifest)
            with patch.object(protocol, "validate", return_value=(candidate, {}, [], [], sources)), redirect_stdout(io.StringIO()):
                self.assertEqual(train.prefix_check(protocol_path, protocol_sha, root / "pass.json"), 0)
                path, value = manifests[("W6", "MERO")]
                value["contrast"] = "W5"; path.write_bytes(protocol.canonical(value))
                (path.parent / "RETURNED.json").write_bytes(protocol.canonical({"status": "STEP_SIZE_MODEL_EXPORTED_NOT_QUALIFIED",
                    "parity_passed": True, "model_manifest": protocol.pin(path)}))
                self.assertEqual(train.prefix_check(protocol_path, protocol_sha, root / "invalid.json"), 2)
            # No candidate.kwph file was ever created; success establishes JSON-only checks.
            self.assertFalse(any(root.rglob("*.kwph")))

    def test_frozen_old_sources_remain_byte_identical(self):
        expected = {
            "weak_phone/model.py": "57f5ead09cc19aea707ea6c4fa9719b7aa4611eab7f8fa397b61f02a53e1fdda",
            "weak_phone/format.py": "50efb699a6dfef2721847f0ce6f0074089c6929c54ab18152b146e121b27c8b9",
            "weak_phone/decoder.py": "868e74cc80dec4047ee2ca275dc87a1a27c92a877558847a6537aff63759d388",
            "weak_phone/train.py": "fad7c3d568d0319a9d905caf1b25d68ab4d297674968e1a986ce0df23ebf0618",
            "request_normalized/protocol.py": "feb709d6055f6b9f4c59b2ee7a0e000a1ef07a17f5ea6d415a36d656132cf408",
            "request_normalized/train.py": "83615c51a11bda8176fb7654ba53db318a7c6d9bb559e9876655b0c8b65ba846",
            "learning_rate/protocol.py": "985c67df0f078f17dab68908e540784ac791d9461a6efeac09bff4c91e223856",
            "learning_rate/train.py": "a70641ad5153002df674d95eddb26382a0055aa05b07f09da3d5c71c0c5fa266",
            "learning_rate/budget.py": "b9f650ff838846c95cc0094346fc30c2ce1d00a70fe9bfa3b436aee5da709ca0",
        }
        for name, digest in expected.items():
            self.assertEqual(hashlib.sha256((REPO / "research/english_kws_v7" / name).read_bytes()).hexdigest(), digest)

    def test_no_neural_runtime_imported(self):
        self.assertTrue(all(name not in sys.modules for name in ("numpy", "torch", "onnxruntime", "transformers")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
