#!/usr/bin/env python3
"""Offline byte/identity/ledger contracts, using constructed fixtures only.

These tests use stdlib and mock objects. They do not download assets, load a real
model, run an acoustic encoder, or qualify any of the recovered control audio.
Run them on the authorized standard free GitHub CPU runner.
"""

from __future__ import annotations

import builtins
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace
import wave


RUNNER_PATH = Path(__file__).with_name("powsm_controls.py")
TASK_ID = "KWS-PHONETIC-INTERVENTION-R1-20261211"


def import_runner(name="powsm_controls_under_test"):
    spec = importlib.util.spec_from_file_location(name, RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


runner = import_runner()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def wav_bytes(pcm, channels=1, sample_width=2, sample_rate=16000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(sample_width)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm)
    return buffer.getvalue()


class Fixture:
    """A new anonymous nine-row corpus of non-speech, never real control bytes."""

    def __init__(self, root):
        self.root = Path(root) / "inference"
        self.root.mkdir()
        (self.root / "inputs").mkdir()
        self.manifest_path = self.root / "manifest.json"
        self.pcm = []
        rows = []
        for index in range(1, 10):
            sid = f"c{index:02d}"
            # Tiny +/- integer steps are software fixtures, not synthetic speech.
            amplitude = index if index < 9 else 0
            pcm = struct.pack("<hh", amplitude, -amplitude) * 8000
            self.pcm.append(pcm)
            raw = wav_bytes(pcm)
            relative = f"inputs/{sid}.wav"
            (self.root / relative).write_bytes(raw)
            rows.append({
                "sample_id": sid, "path": relative,
                "file_sha256": sha256(raw), "pcm_sha256": sha256(pcm),
                "sample_count": 16000, "sample_rate": 16000,
                "format": "wav-pcm-s16le",
            })
        self.manifest = {
            "schema": "kws-powsm-nine-controls-v1",
            "task_id": TASK_ID, "inputs": rows,
        }
        self.sha = self.write()

    def write(self, document=None):
        document = self.manifest if document is None else document
        # Independent serializer: the identity is exact bytes, not JSON style.
        raw = (json.dumps(document, ensure_ascii=False, indent=2) + "\n").encode()
        self.manifest_path.write_bytes(raw)
        return sha256(raw)


class InputIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.fixture = Fixture(self.temporary.name)

    def verify(self, document=None):
        expected = self.fixture.write(document)
        return runner.verify_inputs(self.fixture.manifest_path, expected)

    def test_complete_nine_preserve_exact_input_bytes_and_order(self):
        manifest, pcm = self.verify()
        self.assertEqual(manifest, self.fixture.manifest)
        self.assertEqual([row["sample_id"] for row in manifest["inputs"]],
                         [f"c{i:02d}" for i in range(1, 10)])
        self.assertEqual(len(pcm), 9)
        self.assertEqual(pcm, self.fixture.pcm)

    def test_manifest_byte_identity_cannot_be_replaced_by_semantic_equality(self):
        self.fixture.manifest_path.write_bytes(
            self.fixture.manifest_path.read_bytes() + b"\n")
        with self.assertRaises(ValueError):
            runner.verify_inputs(self.fixture.manifest_path, self.fixture.sha)

    def test_manifest_supplied_hash_must_be_actual_sha256(self):
        for wrong in ("0" * 64, "f" * 63, "G" * 64, ""):
            with self.subTest(wrong=wrong):
                with self.assertRaises(ValueError):
                    runner.verify_inputs(self.fixture.manifest_path, wrong)

    def test_modified_audio_is_rejected_even_when_manifest_is_unchanged(self):
        audio_path = self.fixture.root / "inputs/c04.wav"
        audio = bytearray(audio_path.read_bytes())
        audio[-2] ^= 0x40
        audio_path.write_bytes(audio)
        with self.assertRaises(ValueError):
            self.verify()

    def test_pcm_identity_is_checked_separately_from_valid_wav_identity(self):
        document = copy.deepcopy(self.fixture.manifest)
        document["inputs"][3]["pcm_sha256"] = "a" * 64
        with self.assertRaises(ValueError):
            self.verify(document)

    def test_unexpected_labels_or_source_hints_are_refused(self):
        for key in ("label", "expected_phone", "target_text", "speaker", "engine"):
            for location in ("root", "row"):
                with self.subTest(key=key, location=location):
                    document = copy.deepcopy(self.fixture.manifest)
                    destination = document if location == "root" else document["inputs"][0]
                    destination[key] = "PRIVATE_HINT_MUST_NOT_REACH_MODEL"
                    with self.assertRaises(ValueError):
                        self.verify(document)

    def test_duplicate_ids_are_not_counted_as_nine_distinct_inputs(self):
        document = copy.deepcopy(self.fixture.manifest)
        document["inputs"][1]["sample_id"] = document["inputs"][0]["sample_id"]
        with self.assertRaises(ValueError):
            self.verify(document)

    def test_reordered_inputs_cannot_change_the_frozen_attempt_order(self):
        document = copy.deepcopy(self.fixture.manifest)
        document["inputs"][1], document["inputs"][7] = (
            document["inputs"][7], document["inputs"][1])
        with self.assertRaises(ValueError):
            self.verify(document)

    def test_incomplete_or_expanded_denominator_is_refused(self):
        for rows in (self.fixture.manifest["inputs"][:-1],
                     self.fixture.manifest["inputs"] + [self.fixture.manifest["inputs"][0]]):
            with self.subTest(rows=len(rows)):
                document = copy.deepcopy(self.fixture.manifest)
                document["inputs"] = copy.deepcopy(rows)
                with self.assertRaises(ValueError):
                    self.verify(document)

    def test_anonymous_ids_cannot_be_replaced_by_word_filenames(self):
        document = copy.deepcopy(self.fixture.manifest)
        document["inputs"][0]["path"] = "inputs/private-control-word.wav"
        (self.fixture.root / document["inputs"][0]["path"]).write_bytes(
            (self.fixture.root / "inputs/c01.wav").read_bytes())
        with self.assertRaises(ValueError):
            self.verify(document)

    def test_existing_outside_file_does_not_make_an_escape_path_valid(self):
        original = (self.fixture.root / "inputs/c01.wav").read_bytes()
        outside = Path(self.temporary.name) / "outside.wav"
        outside.write_bytes(original)
        for path in ("../outside.wav", str(outside.resolve())):
            with self.subTest(path=path):
                document = copy.deepcopy(self.fixture.manifest)
                document["inputs"][0]["path"] = path
                with self.assertRaises(ValueError):
                    self.verify(document)

    @unittest.skipIf(os.name == "nt", "standard authorized test runner is Linux")
    def test_symlink_with_correct_audio_bytes_is_refused(self):
        destination = self.fixture.root / "inputs/c01.wav"
        outside = Path(self.temporary.name) / "outside.wav"
        outside.write_bytes(destination.read_bytes())
        destination.unlink()
        destination.symlink_to(outside)
        with self.assertRaises(ValueError):
            self.verify()

    @unittest.skipIf(os.name == "nt", "standard authorized test runner is Linux")
    def test_symlink_input_directory_is_refused(self):
        inputs = self.fixture.root / "inputs"
        outside = Path(self.temporary.name) / "external-inputs"
        inputs.rename(outside)
        inputs.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.verify()

    def test_format_and_frame_count_are_validated_from_audio_bytes(self):
        cases = (
            {"channels": 2, "sample_width": 2, "sample_rate": 16000},
            {"channels": 1, "sample_width": 1, "sample_rate": 16000},
            {"channels": 1, "sample_width": 2, "sample_rate": 8000},
        )
        path = self.fixture.root / "inputs/c03.wav"
        for arguments in cases:
            with self.subTest(arguments=arguments):
                raw = wav_bytes(self.fixture.pcm[2], **arguments)
                path.write_bytes(raw)
                document = copy.deepcopy(self.fixture.manifest)
                document["inputs"][2]["file_sha256"] = sha256(raw)
                with self.assertRaises(ValueError):
                    self.verify(document)

    def test_declared_length_does_not_override_real_length(self):
        for count in (15999, 16001, 16000.0, True):
            with self.subTest(count=count):
                document = copy.deepcopy(self.fixture.manifest)
                document["inputs"][0]["sample_count"] = count
                with self.assertRaises(ValueError):
                    self.verify(document)

    def test_integrity_checks_and_import_do_not_import_neural_packages(self):
        original_import = builtins.__import__

        def stdlib_only(name, *args, **kwargs):
            if name.split(".")[0] in {
                "torch", "torchaudio", "numpy", "espnet", "espnet_model_zoo",
                "transformers",
            }:
                raise AssertionError("Neural dependency reached during offline validation")
            return original_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=stdlib_only):
            separate = import_runner("powsm_offline_import_test")
            _, pcm = separate.verify_inputs(self.fixture.manifest_path, self.fixture.sha)
        self.assertEqual(len(pcm), 9)


class OnceOnlyOutputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / "new-output"

    def test_claim_is_exclusive_even_before_any_audio_starts(self):
        runner.claim_output(self.output)
        self.assertTrue(self.output.is_dir())
        with self.assertRaises(FileExistsError):
            runner.claim_output(self.output)

    def test_preexisting_empty_directory_is_never_reused(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            runner.claim_output(self.output)

    def test_started_without_returned_is_preserved_and_never_reclaimed(self):
        self.output.mkdir()
        started = self.output / "model-load-started.json"
        evidence = b'{"started":true,"returned":false,"model_initializations":1}\n'
        started.write_bytes(evidence)
        with self.assertRaises(FileExistsError):
            runner.claim_output(self.output)
        self.assertEqual(started.read_bytes(), evidence)
        self.assertFalse((self.output / "returned.json").exists())

    def test_json_receipts_are_write_once(self):
        self.output.mkdir()
        receipt_path = self.output / "started.json"
        original = {"task_id": TASK_ID, "started": True}
        runner.write_json(receipt_path, original)
        before = receipt_path.read_bytes()
        with self.assertRaises(FileExistsError):
            runner.write_json(receipt_path, {"task_id": "replacement", "started": False})
        self.assertEqual(receipt_path.read_bytes(), before)


class AssetIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "fixture-weight.bin"
        self.raw = b"constructed identity fixture; never a model checkpoint"
        self.path.write_bytes(self.raw)
        self.metadata = {
            "role": "weights", "path": "fixture-weight.bin",
            "bytes": len(self.raw), "sha256": sha256(self.raw),
        }

    def test_exact_bytes_are_required_without_loading_a_checkpoint(self):
        result = runner.verify_asset(self.path, self.metadata)
        self.assertEqual(result["sha256"], sha256(self.raw))
        replacement = bytearray(self.raw)
        replacement[-1] ^= 0x01
        self.path.write_bytes(replacement)
        with self.assertRaises(ValueError):
            runner.verify_asset(self.path, self.metadata)

    def test_size_identity_and_git_blob_identity_are_independent_checks(self):
        wrong_size = dict(self.metadata, bytes=len(self.raw) + 1)
        with self.assertRaises(ValueError):
            runner.verify_asset(self.path, wrong_size)
        git_metadata = {
            key: value for key, value in self.metadata.items() if key != "sha256"
        }
        git_metadata["git_blob_sha1"] = "0" * 40
        with self.assertRaises(ValueError):
            runner.verify_asset(self.path, git_metadata)

    def test_missing_identity_cannot_be_interpreted_as_verified(self):
        metadata = {key: value for key, value in self.metadata.items()
                    if key != "sha256"}
        with self.assertRaises(ValueError):
            runner.verify_asset(self.path, metadata)


class PublicProjectionTests(unittest.TestCase):
    def receipt(self):
        return {
            "status": "COMPLETED",
            "started": True, "returned": True,
            "model_initialization_attempts": 1,
            "model_initialization_returns": 1,
            "rows": [
                {"sample_id": f"c{i:02d}", "status": "COMPLETED",
                 "forward_started": True, "forward_returned": True}
                for i in range(1, 10)
            ],
        }

    def test_completed_public_report_preserves_counts_without_private_material(self):
        receipt = self.receipt()
        receipt["raw_transcript"] = "SENTINEL_RAW_TRANSCRIPT"
        receipt["diagnostic"] = {"path": "SENTINEL_PRIVATE_PATH",
                                 "secret": "SENTINEL_PRIVATE_SECRET"}
        for row in receipt["rows"]:
            row.update({
                "tokens": ["SENTINEL_PRIVATE_PHONE"],
                "pcm_sha256": "SENTINEL_PRIVATE_HASH",
                "exception": "SENTINEL_PRIVATE_EXCEPTION",
            })
        before = copy.deepcopy(receipt)
        public = runner.public_projection(receipt)
        self.assertEqual(public["registered"], 9)
        self.assertEqual(public["observer_calls_started"], 9)
        self.assertEqual(public["observer_calls_returned"], 9)
        self.assertEqual(public["output_rows_completed"], 9)
        self.assertEqual(public["admission"], "NOT_EVALUATED")
        self.assertIs(public["promotion_allowed"], False)
        serialized = json.dumps(public, ensure_ascii=False)
        self.assertNotIn("SENTINEL_", serialized)
        self.assertNotIn("c01", serialized)
        self.assertEqual(receipt, before)

    def test_arbitrary_status_or_counter_payload_cannot_escape_public_projection(self):
        for field, value in (
            ("status", "SENTINEL_PRIVATE_FAILURE_MESSAGE"),
            ("model_initialization_attempts", {"private": "SENTINEL_COUNT_PAYLOAD"}),
            ("model_initialization_returns", "SENTINEL_COUNT_PAYLOAD"),
        ):
            with self.subTest(field=field):
                receipt = self.receipt()
                receipt[field] = value
                try:
                    public = runner.public_projection(receipt)
                except ValueError:
                    # A rejected projection must be repaired from original evidence,
                    # never silently published. Safe UNKNOWN is also acceptable.
                    continue
                self.assertNotIn("SENTINEL_", json.dumps(public))
                for key in ("model_initialization_attempts", "model_initialization_returns"):
                    count = public[key]
                    self.assertTrue(count is None or (type(count) is int and 0 <= count <= 1))
                if field.startswith("model_initialization"):
                    self.assertIs(public["counter_evidence_valid"], False)
                    self.assertEqual(public["status"], "UNKNOWN")
                    self.assertIsNone(public[field])

    def test_tenth_started_row_cannot_be_silently_truncated_to_nine(self):
        receipt = self.receipt()
        receipt["rows"].append({
            "sample_id": "c10", "status": "COMPLETED",
            "forward_started": True, "forward_returned": True,
        })
        try:
            public = runner.public_projection(receipt)
        except ValueError:
            return  # Refusing inconsistent evidence is a valid safe outcome.
        self.assertEqual(public["status"], "UNKNOWN")
        self.assertIs(public["counter_evidence_valid"], False)
        self.assertIn(public["observer_calls_started"], (None, 10))
        self.assertIn(public["observer_calls_returned"], (None, 10))
        self.assertNotEqual(public["observer_calls_started"], 9)

    def test_no_rows_before_start_still_preserves_the_nine_registered_inputs(self):
        public = runner.public_projection({
            "status": "PREFLIGHT_FAILED",
            "started": False, "returned": False,
            "model_initialization_attempts": 0,
            "model_initialization_returns": 0,
            "rows": [],
        })
        self.assertEqual(public["registered"], 9)
        self.assertEqual(public["observer_calls_started"], 0)
        self.assertEqual(public["observer_calls_returned"], 0)
        self.assertEqual(public["output_rows_completed"], 0)
        self.assertEqual(public["output_rows_not_started"], 9)

    def test_unknown_or_failed_rows_are_not_dropped_from_registered_denominator(self):
        receipt = self.receipt()
        receipt["status"] = "INCOMPLETE"
        receipt["returned"] = False
        receipt["rows"][0].update({
            "status": "STARTED", "forward_started": True, "forward_returned": False,
        })
        receipt["rows"][1].update({
            "status": "FAILED", "forward_started": True, "forward_returned": False,
        })
        receipt["rows"][2].update({
            "status": "NOT_STARTED", "forward_started": False, "forward_returned": False,
        })
        public = runner.public_projection(receipt)
        self.assertEqual(public["registered"], 9)
        self.assertEqual(public["observer_calls_started"], 8)
        self.assertEqual(public["observer_calls_returned"], 6)
        self.assertEqual(public["output_rows_completed"], 6)
        self.assertEqual(public["output_rows_failed"], 1)
        self.assertEqual(public["output_rows_not_started"], 1)
        unreturned = public.get("output_rows_unreturned",
                                public.get("output_rows_unknown_consumed", 0))
        self.assertEqual(unreturned, 1)
        self.assertEqual(
            public["output_rows_completed"] + public["output_rows_failed"]
            + public["output_rows_not_started"] + unreturned, 9)



class RunLifecycleTests(unittest.TestCase):
    """Exercise the real run controller with a fake backend, never model code."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.fixture = Fixture(self.root)
        self.args = SimpleNamespace(
            manifest=self.fixture.manifest_path, manifest_sha256=self.fixture.sha,
            binding=self.root / "binding.json", binding_sha256="1" * 64,
            cache_dir=self.root / "cache", output=self.root / "run-output",
            allow_download=False,
        )
        # Replace only the CLI's trusted identity for a clearly constructed fixture.
        # Production exposes no "accept arbitrary hash" command-line option.
        self.enterContext(mock.patch.object(runner, "FROZEN_MANIFEST_SHA256", self.fixture.sha))
        self.enterContext(mock.patch.object(runner, "verify_binding", return_value={
            "dispatch_id": "constructed-unit-fixture",
            "environment": "constructed-unit-fixture", "runtime_id": "unit-test",
            "max_wall_seconds": 60,
        }))
        self.enterContext(mock.patch.object(runner, "runtime_preflight", return_value={"status": "READY"}))
        self.enterContext(mock.patch.object(runner, "resource_snapshot", return_value={"fixture_only": True}))
        self.enterContext(mock.patch.object(runner.signal, "signal", return_value=None))
        self.enterContext(mock.patch.object(runner.signal, "alarm", return_value=0))
        self.config = {
            "model": "espnet_ctc", "encoder": "e_branchformer_ctc",
            "preprocessor_conf": {"speech_length": 20},
            "normalize_conf": {"stats_file": "exp/s2t_stats_raw_bpe40000/train/feats_stats.npz"},
            "encoder_conf": {}, "promptencoder_conf": {},
        }
        yaml_stub = SimpleNamespace(
            safe_load=lambda raw: copy.deepcopy(self.config),
            safe_dump=lambda value, stream, **kwargs: stream.write(json.dumps(value)),
        )
        self.enterContext(mock.patch.dict(sys.modules, {"yaml": yaml_stub}))
        paths = {}
        for role in ("config", "normalization", "weights"):
            path = self.root / ("constructed-" + role)
            path.write_bytes(("constructed " + role).encode())
            paths[role] = path
        self.paths = paths
        self.asset_return = (
            [{"role": role, "path": path.name, "sha256": sha256(path.read_bytes()),
              "bytes": path.stat().st_size} for role, path in paths.items()],
            paths,
        )
        self.model = SimpleNamespace(
            token_list=["<blank>", "<na>", "<unk>", "<pr>", "/fixture/"], blank_id=0)

    def capture_fixture(self, model, pcm, output, sample_id, native_returned):
        self.assertIs(model, self.model)
        self.assertEqual(pcm, self.fixture.pcm[int(sample_id[1:]) - 1])
        native_returned()
        return {"constructed_fixture_only": True, "sample_id": sample_id}

    def test_bad_asset_identity_stops_before_any_model_initialization(self):
        bad_weight = self.paths["weights"]
        metadata = {"role": "weights", "path": bad_weight.name,
                    "bytes": bad_weight.stat().st_size, "sha256": "f" * 64}

        def reject_bad_asset(*args):
            runner.verify_asset(bad_weight, metadata)
            self.fail("The deliberately wrong weight hash must be rejected")

        with mock.patch.object(runner, "acquire_assets", side_effect=reject_bad_asset), \
                mock.patch.object(runner, "load_backend") as load, \
                mock.patch.object(runner, "capture_one") as capture:
            public = runner.run_once(self.args)
        load.assert_not_called()
        capture.assert_not_called()
        self.assertEqual(public["status"], "FAILED")
        self.assertEqual(public["model_initialization_attempts"], 0)
        self.assertEqual(public["observer_calls_started"], 0)
        self.assertEqual(public["output_rows_not_started"], 9)
        receipt = json.loads((self.args.output / "returned.json").read_text())
        self.assertEqual(len(receipt["rows"]), 9)

    def test_model_load_failure_is_consumed_and_never_looks_like_zero_attempts(self):
        with mock.patch.object(runner, "acquire_assets", return_value=self.asset_return), \
                mock.patch.object(runner, "load_backend", side_effect=RuntimeError("CONSTRUCTED_LOAD_FAILURE")) as load, \
                mock.patch.object(runner, "capture_one") as capture:
            public = runner.run_once(self.args)
        load.assert_called_once()
        capture.assert_not_called()
        self.assertEqual(public["status"], "FAILED")
        self.assertEqual(public["model_initialization_attempts"], 1)
        self.assertEqual(public["model_initialization_returns"], 0)
        self.assertEqual(public["observer_calls_started"], 0)
        self.assertEqual(public["output_rows_not_started"], 9)

    def test_complete_controller_uses_one_load_and_nine_captures_and_refuses_replay(self):
        with mock.patch.object(runner, "acquire_assets", return_value=self.asset_return), \
                mock.patch.object(runner, "load_backend", return_value=self.model) as load, \
                mock.patch.object(runner, "capture_one", side_effect=self.capture_fixture) as capture:
            public = runner.run_once(self.args)
            returned_path = self.args.output / "returned.json"
            preserved = returned_path.read_bytes()
            with self.assertRaises(FileExistsError):
                runner.run_once(self.args)
        load.assert_called_once()
        self.assertEqual(capture.call_count, 9)
        self.assertEqual([call.args[3] for call in capture.call_args_list],
                         [f"c{i:02d}" for i in range(1, 10)])
        self.assertEqual(public["status"], "COMPLETED")
        self.assertEqual(public["observer_calls_started"], 9)
        self.assertEqual(public["observer_calls_returned"], 9)
        self.assertEqual(public["output_rows_completed"], 9)
        self.assertEqual(returned_path.read_bytes(), preserved)

    def test_midrun_output_failure_keeps_native_return_and_remaining_denominator(self):
        calls = []

        def capture_then_fail(model, pcm, output, sample_id, native_returned):
            calls.append(sample_id)
            native_returned()
            if sample_id == "c03":
                raise OSError("SENTINEL_PRIVATE_OUTPUT_FAILURE")
            return {"constructed_fixture_only": True}

        with mock.patch.object(runner, "acquire_assets", return_value=self.asset_return), \
                mock.patch.object(runner, "load_backend", return_value=self.model), \
                mock.patch.object(runner, "capture_one", side_effect=capture_then_fail):
            public = runner.run_once(self.args)
        self.assertEqual(calls, ["c01", "c02", "c03"])
        self.assertEqual(public["status"], "FAILED")
        self.assertEqual(public["observer_calls_started"], 3)
        self.assertEqual(public["observer_calls_returned"], 3)
        self.assertEqual(public["output_rows_completed"], 2)
        self.assertEqual(public["output_rows_failed"], 1)
        self.assertEqual(public["output_rows_not_started"], 6)
        self.assertNotIn("SENTINEL_", json.dumps(public))
        receipt = json.loads((self.args.output / "returned.json").read_text())
        self.assertEqual(len(receipt["rows"]), 9)
        self.assertTrue(receipt["rows"][2]["forward_returned"])
        self.assertTrue(all(row["status"] == "NOT_STARTED" for row in receipt["rows"][3:]))
        self.assertIn("SENTINEL_PRIVATE_OUTPUT_FAILURE",
                      (self.args.output / "failure-private.txt").read_text())


if __name__ == "__main__":
    unittest.main()

