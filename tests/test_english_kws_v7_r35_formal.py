"""Source-only gate tests; fixtures are not audio, results, or public receipts."""
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import wave

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "research/english_kws_v7/r35_formal"
sys.path.insert(0, str(CODE))
import common
import intake_g1
import prepare
import verify_g1


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


def cohort(role):
    rows = []
    offset = 0 if role == common.CAL else 1000
    people = common.ROLES[role] // 12
    for person in range(people):
        for condition in common.NAMES + common.OPEN:
            index = offset + len(rows)
            rows.append({"id": f"{index:032x}", "seed": index,
                         "parent_id": f"vctk-speaker:p{offset + person:03d}",
                         "voice_family": f"vctk-speaker:p{offset + person:03d}",
                         "engine": ("first" if person < people // 2 else "shared") if role == common.CAL
                                   else ("held" if person < people // 2 else "shared"),
                         "condition_id": condition, "source_request": {"fixture": True}})
    return {"role": role, "batch_id": f"fixture-{role}", "rows": rows}


def decisions(design):
    return {row["id"]: {"result": {"prediction": row["condition_id"]
           if row["condition_id"] in common.NAMES else "OTHER"}} for row in design["rows"]}


def gate(design, predictions):
    value = verify_g1.adjudicate(design, predictions, design["role"])
    value.update({"schema": "kws-r35-prospective-g1-result-v1", "study_id": common.STUDY_ID,
                  "role": design["role"], "planned_rows": len(design["rows"]),
                  "receipt_count": 4 * len(design["rows"]), "training_authority": False})
    return value


class GateRules(unittest.TestCase):
    def setUp(self):
        self.cal, self.blind = cohort(common.CAL), cohort(common.BLIND)

    def test_frozen_strict_cut_boundaries_and_invalid_values(self):
        for name, cut in common.CUTS.items():
            self.assertEqual(common.fixed_prediction(name, cut), "OTHER")
            self.assertEqual(common.fixed_prediction(name, cut + 1e-9), name)
        self.assertEqual(common.fixed_prediction("OTHER", 100), "OTHER")
        for value in (float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                common.fixed_prediction("MERO", value)

    def test_calibration_requires_zero_all_named_wrong_acceptances(self):
        output = decisions(self.cal)
        self.assertTrue(verify_g1.adjudicate(self.cal, output, common.CAL)["passed"])
        open_row = next(row for row in self.cal["rows"] if row["condition_id"] == "OPEN_PLAIN")
        output[open_row["id"]]["result"]["prediction"] = "MIRO"
        measured = verify_g1.adjudicate(self.cal, output, common.CAL)
        self.assertFalse(measured["passed"])
        self.assertEqual(measured["counts"]["wrong_named_acceptances"], 1)
        self.assertEqual(measured["counts"]["target_false_accepts"], {"MERO": 0, "VOSEN": 0})

    def test_calibration_support_is_required_in_both_engines(self):
        output = decisions(self.cal)
        for row in self.cal["rows"]:
            if row["engine"] == "shared":
                output[row["id"]]["result"]["prediction"] = "OTHER"
        self.assertFalse(verify_g1.adjudicate(self.cal, output, common.CAL)["passed"])

    def test_blind_exact_original_class_boundary(self):
        output = decisions(self.blind)
        for name in common.NAMES:
            selected = [row for row in self.blind["rows"] if row["condition_id"] == name
                        and row["engine"] == "held"]
            for row in selected[:2]:
                output[row["id"]]["result"]["prediction"] = "OTHER"
        measured = gate(self.blind, output)
        self.assertTrue(measured["passed"])
        self.assertEqual(set(measured["counts"]["own_supported"].values()), {10})
        self.assertEqual(set(measured["counts"]["by_engine"]["held"].values()), {4})
        self.assertEqual(measured["target_non_target_denominator"], {"MERO": 132, "VOSEN": 132})
        intake_g1.passing(measured)
        third = next(row for row in self.blind["rows"] if row["condition_id"] == "MERO"
                     and row["engine"] == "held" and output[row["id"]]["result"]["prediction"] == "MERO")
        output[third["id"]]["result"]["prediction"] = "OTHER"
        self.assertFalse(verify_g1.adjudicate(self.blind, output, common.BLIND)["passed"])

    def test_blind_near_false_accept_policy_is_preserved(self):
        output = decisions(self.blind)
        open_row = next(row for row in self.blind["rows"] if row["condition_id"] == "HEY")
        output[open_row["id"]]["result"]["prediction"] = "MIRO"
        self.assertTrue(verify_g1.adjudicate(self.blind, output, common.BLIND)["passed"])
        output[open_row["id"]]["result"]["prediction"] = "MERO"
        self.assertFalse(verify_g1.adjudicate(self.blind, output, common.BLIND)["passed"])

    def test_missing_planned_row_cannot_shrink_denominator(self):
        output = decisions(self.blind)
        output.pop(next(iter(output)))
        with self.assertRaisesRegex(ValueError, "FULL_PLANNED_GATE_UNIVERSE"):
            verify_g1.adjudicate(self.blind, output, common.BLIND)

    def test_intake_rejects_claimed_pass_with_false_accept_or_inflated_engine(self):
        measured = gate(self.blind, decisions(self.blind))
        intake_g1.passing(measured)
        changed = copy.deepcopy(measured)
        changed["counts"]["target_false_accepts"]["MERO"] = 1
        with self.assertRaises(ValueError):
            intake_g1.passing(changed)
        changed = copy.deepcopy(measured)
        changed["counts"]["by_engine"]["held"]["MERO"] = 7
        changed["counts"]["by_engine"]["shared"]["MERO"] = 5
        with self.assertRaises(ValueError):
            intake_g1.passing(changed)


class RegistrationBoundary(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.study = Path(self.temp.name)
        dump(self.study / "source/source-plan.json", {"fixture": True})
        dump(self.study / "history.json", ["a" * 64])
        self.designs = {role: cohort(role) for role in common.ROLES}
        self.p = {"candidate_model_sha256": "b" * 64, "source_implementation_sha256": "c" * 64,
                  "observer_implementation_sha256": "d" * 64,
                  "source_plan_sha256": common.sha(self.study / "source/source-plan.json"),
                  "history_sha256": common.sha(self.study / "history.json")}
        self.refresh()

    def refresh(self):
        parents = []
        for role, design in self.designs.items():
            dump(self.study / role / "design.json", design)
            seen = set()
            for row in design["rows"]:
                if row["parent_id"] not in seen:
                    parents.append({"parent_id": row["parent_id"], "role": role, "engine": row["engine"]})
                    seen.add(row["parent_id"])
        self.p["source_parents"] = parents
        self.reg = {"schema": "kws-r35-formal-registration-v1", "study_id": common.STUDY_ID,
                    "protocol_sha256": "e" * 64, "training_authority": False,
                    "source_plan_file": "source/source-plan.json", "history_file_sha256": self.p["history_sha256"],
                    **{key: value for key, value in self.p.items() if key != "history_sha256"},
                    "preregistered": {role: {"planned": len(d["rows"]), "batch_id": d["batch_id"],
                        "design_sha256": common.sha(self.study / role / "design.json")}
                        for role, d in self.designs.items()}}
        dump(self.study / "registration.json", self.reg)

    def check(self):
        with mock.patch.object(common, "protocol", return_value=self.p), \
             mock.patch.object(common, "public", return_value=common.registration_commitment(self.study, self.p)):
            return common.check_registration(self.study, self.study / "protocol.json", "e" * 64,
                                             self.study, "f" * 40 + ":fixture.json")

    def test_complete_disjoint_whole_parent_design(self):
        _, designs, history, _ = self.check()
        self.assertEqual({role: len(d["rows"]) for role, d in designs.items()}, common.ROLES)
        self.assertEqual(history, {"a" * 64})

    def test_same_physical_parent_across_engines_is_not_independent(self):
        left = self.designs[common.CAL]["rows"][0]["parent_id"]
        right = self.designs[common.BLIND]["rows"][0]["parent_id"]
        for row in self.designs[common.BLIND]["rows"]:
            if row["parent_id"] == right:
                row["parent_id"] = row["voice_family"] = left
        self.refresh()
        with self.assertRaisesRegex(ValueError, "DISJOINT_WHOLE_SPEAKERS"):
            self.check()

    def test_blind_must_contain_engine_absent_from_calibration(self):
        for row in self.designs[common.BLIND]["rows"]:
            if row["engine"] == "held":
                row["engine"] = "first"
        self.refresh()
        with self.assertRaisesRegex(ValueError, "WHOLLY_HELD_BLIND_ENGINE"):
            self.check()

    def test_repeated_seed_and_omitted_condition_are_rejected(self):
        self.designs[common.BLIND]["rows"][0]["seed"] = self.designs[common.CAL]["rows"][0]["seed"]
        self.refresh()
        with self.assertRaisesRegex(ValueError, "DISJOINT_IDS_AND_SEEDS"):
            self.check()
        self.designs[common.BLIND] = cohort(common.BLIND)
        self.designs[common.BLIND]["rows"][0]["condition_id"] = "MIRO"
        self.refresh()
        with self.assertRaisesRegex(ValueError, "TWELVE_WHOLE_PARENT_CONDITIONS"):
            self.check()

    def test_changed_history_or_public_hash_is_rejected(self):
        dump(self.study / "history.json", ["a" * 64, "f" * 64])
        with self.assertRaisesRegex(ValueError, "FROZEN_PCM_HISTORY"):
            self.check()

    def test_public_projection_contains_no_private_rows_or_parents(self):
        projection = common.registration_commitment(self.study, self.p)
        encoded = json.dumps(projection)
        self.assertNotIn("vctk-speaker", encoded)
        self.assertNotIn("source_request", encoded)
        self.assertNotIn("seed", encoded)
        self.assertEqual(set(projection["design_sha256"]), set(common.ROLES))
        self.assertFalse(projection["training_authority"])

    def test_same_commit_cannot_authorize_blind_or_intake(self):
        with mock.patch.object(common, "git") as git:
            with self.assertRaisesRegex(ValueError, "DISTINCT_PROTECTED_COMMITMENTS"):
                common.before(self.study, "a" * 40 + ":registration.json", "a" * 40 + ":calibration.json")
            git.assert_not_called()

    def test_unexpected_public_repository_fails_before_reading_a_commit(self):
        with mock.patch.object(common, "git", return_value=b"https://github.com/fixture/another.git\n") as git:
            with self.assertRaisesRegex(ValueError, "EXPECTED_PUBLIC_DATA_ORIGIN"):
                common.public(self.study, "a" * 40 + ":registration.json")
            self.assertEqual(git.call_count, 1)

    def test_builder_cannot_prepare_after_source_first_attempt(self):
        dump(self.study / common.CAL / "SOURCE_STARTED.json", {"fixture": True})
        with self.assertRaisesRegex(ValueError, "NO_FORMAL_AUDIO_BEFORE_REGISTRATION"):
            # Existing registration is not needed for this isolated boundary test.
            (self.study / "registration.json").unlink()
            prepare.run(type("Args", (), {"study": self.study})())


class AnonymousBytes(unittest.TestCase):
    def test_empty_original_asr_text_remains_accepted_diagnostic_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); ident = "0" * 32
            for provider in ("qwen", "whisper", "parakeet"):
                text = {"type": "builtins.str", "value": ""}
                value = {"fields": {"text": text}}
                if provider == "qwen":
                    value = {"type": "builtins.list", "items": [value]}
                elif provider == "parakeet":
                    value = {"fields": {"stdout": text, "stderr": text,
                                        "returncode": {"type": "builtins.int", "value": 0}}}
                    (folder / (ident + ".native-stdout")).write_bytes(b"")
                    (folder / (ident + ".native-stderr")).write_bytes(b"")
                path = folder / (ident + ".native-return.json")
                envelope = {"schema": "kws-private-native-first-return-v1", "provider": provider,
                            "value": value, "payload_files": {}, "structurally_complete": True,
                            "capture_before_materialization": True, "quality_validation_applied": False}
                dump(path, envelope)
                seal = {"native_return": common.sha(path)}
                verify_g1.native_return(folder, ident, provider, seal, {"transcript": ""}, 2400)
                with self.assertRaisesRegex(ValueError, "ORIGINAL_NATIVE_TEXT_JOIN"):
                    verify_g1.native_return(folder, ident, provider, seal, {"transcript": "invented"}, 2400)

    def test_native_first_return_cannot_be_replaced_after_materialization(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); ident = "0" * 32
            name = ident + ".native-return-000.bin"
            raw = struct.pack("<f", 0.25) * (7 * 392)
            (folder / name).write_bytes(raw)
            value = {"fields": {"logits": {"type": "torch.Tensor", "dtype": "torch.float32",
                     "shape": [1, 7, 392], "device": "cpu", "byteorder": "little", "file": name}}}
            path = folder / (ident + ".native-return.json")
            dump(path, {"schema": "kws-private-native-first-return-v1", "provider": "phoneme",
                        "value": value, "payload_files": {name: {"bytes": len(raw), "sha256": common.sha(folder / name)}},
                        "structurally_complete": True, "capture_before_materialization": True,
                        "quality_validation_applied": False})
            seal = {"native_return": common.sha(path)}
            capture = {"logits_sha256": common.sha(folder / name)}
            verify_g1.native_return(folder, ident, "phoneme", seal, capture, 2400)
            (folder / name).write_bytes(bytes(len(raw)))
            with self.assertRaisesRegex(ValueError, "ORIGINAL_NATIVE_PAYLOAD_BYTES"):
                verify_g1.native_return(folder, ident, "phoneme", seal, capture, 2400)

    def test_only_manifest_and_anonymous_wavs_may_enter_encoders(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); ident = "0" * 32
            pcm = struct.pack("<h", 1) * 2400
            wav = folder / (ident + ".wav")
            with wave.open(str(wav), "wb") as out:
                out.setparams((1, 2, 16000, 2400, "NONE", "not compressed")); out.writeframes(pcm)
            row = {"id": ident, "samples": 2400, "wav_sha256": common.sha(wav),
                   "pcm_sha256": hashlib.sha256(pcm).hexdigest()}
            path = folder / "manifest.json"
            dump(path, {"schema": 1, "sample_rate": 16000, "rows": [row]})
            self.assertEqual(common.manifest(path, common.sha(path), 1), [row])
            dump(folder / "labels.json", {"fixture": True})
            with self.assertRaisesRegex(ValueError, "ANONYMOUS_WAV_ONLY_DIRECTORY"):
                common.manifest(path, common.sha(path), 1)

    def test_duplicate_json_and_nonfinite_input_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "value.json"
            for content in ('{"passed":false,"passed":true}', '{"margin":NaN}'):
                path.write_text(content)
                with self.assertRaises(ValueError):
                    common.read(path)

    def test_native_argmax_first_index_tie_and_invalid_bytes(self):
        raw = struct.pack("<392f", *([1.0] * 392))
        self.assertEqual(verify_g1.argmax(verify_g1.floats(raw)), [0])
        for raw in (b"a", struct.pack("<f", float("nan"))):
            with self.assertRaises(ValueError):
                verify_g1.floats(raw)


class SourceCompletionAndTimeout(unittest.TestCase):
    def test_child_completion_cannot_hide_failed_parent_or_modified_logs(self):
        with tempfile.TemporaryDirectory() as temp:
            study = Path(temp); stage = study / common.CAL; stage.mkdir()
            supervisor = study / "run_source.py"; supervisor.write_text("# byte fixture, never executed\n")
            dump(study / "registration.json", {"fixture": True})
            dump(study / "source/source-plan.json", {"assets": [
                {"path": str(supervisor), "sha256": common.sha(supervisor)}]})
            dump(stage / "SOURCE_STARTED.json", {"fixture": True})
            dump(stage / "SOURCE_COMPLETED.json", {"role": common.CAL, "rows": 72, "native_first_returns": 72,
                 "started_sha256": common.sha(stage / "SOURCE_STARTED.json")})
            dump(stage / "SOURCE_SUPERVISOR_STARTED.json", {"schema": "kws-r36-source-supervisor-v1",
                 "study_id": common.STUDY_ID, "role": common.CAL, "planned_rows": 72,
                 "supervisor_code_sha256": common.sha(supervisor), "first_attempt_only": True,
                 "role_timeout_seconds": 1800, "registration_sha256": common.sha(study / "registration.json")})
            with self.assertRaises(ValueError):
                common.completed_source(stage)
            for name in ("source.private.stdout.log", "source.private.stderr.log"):
                (stage / name).write_bytes(b"")
            dump(stage / "SOURCE_SUPERVISOR_COMPLETED.json", {
                 "schema": "kws-r36-source-supervisor-completion-v1", "role": common.CAL,
                 "planned_rows": 72, "child_exit_code": 0, "retry_attempts": 0, "elapsed_seconds": 1.0,
                 "supervisor_receipt_sha256": common.sha(stage / "SOURCE_SUPERVISOR_STARTED.json"),
                 "source_completion_sha256": common.sha(stage / "SOURCE_COMPLETED.json"),
                 **{field: {"bytes": 0, "sha256": common.sha(stage / filename)} for field, filename in
                    (("private_stdout", "source.private.stdout.log"), ("private_stderr", "source.private.stderr.log"))}})
            common.completed_source(stage)
            dump(stage / "SOURCE_SUPERVISOR_FAILED.json", {"fixture": True})
            with self.assertRaisesRegex(ValueError, "NO_FAILED_SOURCE_ROLE"):
                common.completed_source(stage)
            (stage / "SOURCE_SUPERVISOR_FAILED.json").unlink()
            (stage / "source.private.stderr.log").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SOURCE_PARENT_PRIVATE_LOG_BYTES"):
                common.completed_source(stage)

    @unittest.skipUnless(os.name == "posix" and Path("/proc").is_dir(), "Linux process-group contract")
    def test_timed_out_stage_cannot_leave_its_child_running(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "child.pid"
            child = "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)"
            program = ("import pathlib,signal,subprocess,sys,time; "
                       "signal.signal(signal.SIGTERM,signal.SIG_IGN); "
                       "p=subprocess.Popen([sys.executable,'-I','-S','-c',sys.argv[2]]); "
                       "pathlib.Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60)")
            with open(os.devnull, "wb") as sink:
                with self.assertRaises(subprocess.TimeoutExpired):
                    common.bounded_process([sys.executable, "-I", "-S", "-c", program, str(path), child],
                                           stdout=sink, stderr=sink, timeout=.5, grace=.1)
            self.assertTrue(path.is_file(), "fixture must actually start the grandchild")
            status = Path("/proc") / path.read_text() / "stat"
            # An already dead child can briefly remain a zombie until init reaps
            # it; it must never remain a running/sleeping native worker.
            if status.exists():
                self.assertEqual(status.read_text().split(") ", 1)[1][0], "Z")


if __name__ == "__main__":
    unittest.main()
