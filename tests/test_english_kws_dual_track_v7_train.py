"""Source-only frozen G3 training-plan contracts; no torch/model/audio execution."""
from __future__ import annotations

import copy
import io
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import english_kws_dual_track_v7_train as trainer
import verify_v7_pytorch_c11_parity as parity


class V7TrainingPlanTests(unittest.TestCase):
    def test_failed_forward_preserves_entered_and_completed_counts(self):
        counts=trainer.ExecutionCounts()
        self.assertEqual(counts.call("train", lambda value:value+1, 2),3)
        counts.updates=1
        self.assertEqual(counts.call("frozen_reload_alignment", lambda value:value, 3),3)
        def interrupted(_value):
            raise RuntimeError("fixture interruption; no model")
        with self.assertRaisesRegex(RuntimeError,"fixture interruption"):
            counts.call("frozen_reload_alignment", interrupted, None)
        report=counts.report()
        self.assertEqual(report["actual_optimizer_updates"],1)
        self.assertEqual(report["actual_training_forwards"],1)
        self.assertEqual(report["actual_development_forwards"],0)
        self.assertEqual(report["actual_auxiliary_forwards"]["frozen_reload_alignment"],1)
        self.assertEqual(report["attempted_forwards"]["frozen_reload_alignment"],2)
        self.assertEqual(report["auxiliary_forward_total"],1)

    def ready_plan_fixture(self, candidates=("MERO", "VOSEN")):
        """Identity fixture only; no actual gate or training qualification is issued."""
        plan = trainer.load_plan()
        ipa = trainer.ipa
        final = dict(protocol_sha256=ipa.REGISTRY_SHA256,
            scoring_protocol_sha256=ipa.R16_SOURCE_PROTOCOL_SHA256,
            scorer_sha256=ipa.R13_SCORER_SHA256, thresholds_sha256=ipa.digest("fixture-lock"),
            gates={role:ipa.digest(["fixture-gate",role]) for role in ipa.GATES},
            native_acquisition={role:{key:ipa.digest(["fixture-native",role,key]) for key in ipa.NATIVE_DIGESTS}
                                for role in ipa.NATIVE_SIZES},
            formal_batch_id="schema-fixture-only", formal_evidence_sha256=ipa.digest("fixture-evidence"),
            model_gguf_sha256=ipa.digest("fixture-model"), source_lineage_sha256=ipa.digest("fixture-lineage"),
            g1_files={name:ipa.digest(["fixture-g1",name]) for name in ipa.R13_G1_FILES})
        final["g1_files"]["THRESHOLDS.json"] = final["thresholds_sha256"]
        release = dict(final_ipa=final, runtime_mode="research-uint32-seed-native-token-plan",
            tts_binary_sha256=ipa.digest("fixture-binary"), confirmation_receipt_sha256=ipa.digest("fixture-confirmation"),
            packet_files_sha256=ipa.digest("fixture-files"),
            snapshots={candidate:ipa.digest(["fixture-snapshot",candidate]) for candidate in candidates})
        plan.update(enabled=True, status="READY_FOR_MULTISOURCE_G3", source_plan_sha256=ipa.digest("fixture-plan"),
                    research_release=release)
        plan["execution"]["enabled"] = True
        plan["source_bundle"].update(status="BOUND",source_plan_sha256=plan["source_plan_sha256"],
            source_run={"fixture_only":True}, donor_reference=final["source_lineage_sha256"],
            runtime_mode=release["runtime_mode"],model_gguf_sha256=final["model_gguf_sha256"],
            tts_binary_sha256=release["tts_binary_sha256"])
        return plan

    def test_only_nonempty_qualified_candidate_subsets_are_released(self):
        for candidates in (("MERO",), ("VOSEN",), ("MERO", "VOSEN")):
            with self.subTest(candidates=candidates):
                plan=self.ready_plan_fixture(candidates)
                self.assertIs(trainer.validate_training_plan(plan),plan)
                self.assertEqual(set(plan["candidates"]), {"MERO","VOSEN"})
        for candidates in ((), ("MERO","UNREGISTERED")):
            with self.subTest(candidates=candidates), self.assertRaisesRegex(ValueError,"CANDIDATE_SNAPSHOT_PINS"):
                trainer.validate_training_plan(self.ready_plan_fixture(candidates))
        for attack in ("shared", "zero", "invalid"):
            plan=self.ready_plan_fixture()
            plan["research_release"]["snapshots"]["VOSEN"] = (
                plan["research_release"]["snapshots"]["MERO"] if attack=="shared" else "0"*64 if attack=="zero" else "invalid")
            with self.subTest(attack=attack), self.assertRaisesRegex(ValueError,"CANDIDATE_SNAPSHOT_PINS"):
                trainer.validate_training_plan(plan)

    def test_unqualified_candidate_stops_before_confirmation_pcm_or_torch(self):
        plan=self.ready_plan_fixture(("MERO",))
        with patch.object(trainer,"load_plan",return_value=plan), \
             patch.object(trainer,"guard",return_value={}), \
             patch.object(trainer,"verify_confirmation") as confirmation, \
             patch.object(trainer,"verify_training_snapshot") as snapshot, \
             patch.object(trainer,"read_pcm") as pcm, \
             self.assertRaisesRegex(ValueError,"CANDIDATE_NOT_ADMITTED_FOR_THIS_RELEASE"):
            trainer.run("does-not-exist", "VOSEN", "must-not-be-created")
        confirmation.assert_not_called();snapshot.assert_not_called();pcm.assert_not_called()

    def parity_plan_fixture(self, root):
        """Existing handoff metadata shape only; no model or source snapshot."""
        plan = self.ready_plan_fixture(("MERO",))
        plan["source_bundle"]["source_run"] = {"run_id": 101, "commit": "a" * 40}
        plan_raw = (json.dumps(plan, ensure_ascii=False, indent=2) + "\n").encode()
        binding = {
            "schema": "kws-v7-real-training-artifacts-v1", "enabled": True,
            "pipeline_commit": "b" * 40,
            "code_pins": {name: trainer.sha(name.encode()) for name in parity.handoff.CODE_FILES},
            "training_plan_sha256": trainer.sha(plan_raw),
            "artifacts": {"MERO": {
                "id": 303, "name": "v7-train-dev-mero-101", "bytes": 100,
                "sha256": "c" * 64, "run_id": 101, "job_id": 202,
                "head_sha": "a" * 40, "custody_sha256": "d" * 64,
            }},
        }
        model = {
            "schema": "english-kws-dual-track-v7-model-manifest-v1",
            "candidate": "MERO", "candidate_id": "hey-mero-v7",
            "training_plan_sha256": trainer.sha(trainer.canonical(plan)),
            "source_bundle_sha256": plan["source_plan_sha256"],
        }
        (root / "plan.json").write_bytes(plan_raw)
        (root / "binding.json").write_bytes(trainer.canonical(binding) + b"\n")
        (root / "MODEL_MANIFEST.json").write_bytes(trainer.canonical(model) + b"\n")
        return plan, binding, model

    def parity_fixture_run(self, root, candidate="MERO"):
        return parity.run(root / "missing-snapshot", candidate, root / "models", root / "runner",
                          root / "must-not-be-created.json", 0.002, 0.002,
                          plan_path=root / "plan.json", binding_path=root / "binding.json")

    def test_parity_uses_external_plan_and_preserves_both_digest_meanings(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan, binding, model = self.parity_plan_fixture(root)
            actual, manifest, identity = parity.load_plan_binding(
                root / "plan.json", root / "binding.json", root / "MODEL_MANIFEST.json", "MERO")
            self.assertEqual(actual, plan)
            self.assertEqual(manifest, model)
            self.assertNotEqual(binding["training_plan_sha256"], model["training_plan_sha256"])
            self.assertEqual(identity["training_plan_file_sha256"], binding["training_plan_sha256"])
            self.assertEqual(identity["training_plan_sha256"], model["training_plan_sha256"])
            for field, filename in [("training_artifacts_binding_sha256", "binding.json"),
                                    ("model_manifest_sha256", "MODEL_MANIFEST.json")]:
                self.assertEqual(identity[field], trainer.sha((root / filename).read_bytes()))
            with patch.object(trainer, "load_plan", side_effect=AssertionError("default plan must stay unread")), \
                 patch.object(trainer, "verify_training_snapshot", side_effect=RuntimeError("fixture stop before PCM")) as snapshot, \
                 patch.object(trainer, "read_pcm") as pcm, patch.object(trainer, "build_model") as build, \
                 self.assertRaisesRegex(RuntimeError, "fixture stop before PCM"):
                self.parity_fixture_run(root)
            snapshot.assert_called_once_with(root / "missing-snapshot", "MERO", plan)
            pcm.assert_not_called(); build.assert_not_called()
            self.assertFalse((root / "must-not-be-created.json").exists())

    def test_parity_rejects_reencoded_or_mismatched_plan_before_pcm(self):
        cases = ["reencoded", "canonical-is-raw", "source", "candidate", "changed-plan", "artifact"]
        for attack in cases:
            with self.subTest(attack=attack), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                plan, binding, model = self.parity_plan_fixture(root)
                reason = "PARITY_MODEL_TRAINING_PLAN_BINDING"
                if attack == "reencoded":
                    (root / "plan.json").write_bytes((root / "plan.json").read_bytes() + b"\n")
                    reason = "EXACT_RELEASE_CANDIDATE_ARTIFACT_ROSTER"
                elif attack == "canonical-is-raw":
                    model["training_plan_sha256"] = binding["training_plan_sha256"]
                elif attack == "source":
                    model["source_bundle_sha256"] = "e" * 64
                elif attack == "candidate":
                    model["candidate_id"] = "hey-vosen-v7"
                elif attack == "changed-plan":
                    plan["next_main_before"] = "e" * 40
                    raw = trainer.canonical(plan) + b"\n"
                    (root / "plan.json").write_bytes(raw)
                    binding["training_plan_sha256"] = trainer.sha(raw)
                elif attack == "artifact":
                    binding["artifacts"]["MERO"]["head_sha"] = "e" * 40
                    reason = "REAL_CANDIDATE_ARTIFACT_PIN"
                (root / "binding.json").write_bytes(trainer.canonical(binding) + b"\n")
                (root / "MODEL_MANIFEST.json").write_bytes(trainer.canonical(model) + b"\n")
                with patch.object(trainer, "verify_training_snapshot") as snapshot, \
                     patch.object(trainer, "read_pcm") as pcm, patch.object(trainer, "build_model") as build, \
                     self.assertRaisesRegex(ValueError, reason):
                    self.parity_fixture_run(root)
                snapshot.assert_not_called(); pcm.assert_not_called(); build.assert_not_called()

    def test_parity_disabled_and_unqualified_plans_stop_before_snapshot(self):
        for disabled in (False, True):
            with self.subTest(disabled=disabled), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                self.parity_plan_fixture(root)
                if disabled:
                    (root / "plan.json").write_bytes(trainer.canonical(trainer.load_plan()))
                reason = "PARITY_REQUIRES_BOUND_TRAINING_PLAN" if disabled else "CANDIDATE_NOT_ADMITTED_FOR_THIS_RELEASE"
                with patch.object(trainer, "verify_training_snapshot") as snapshot, \
                     patch.object(trainer, "read_pcm") as pcm, patch.object(trainer, "build_model") as build, \
                     self.assertRaisesRegex(ValueError, reason):
                    self.parity_fixture_run(root, "VOSEN")
                snapshot.assert_not_called(); pcm.assert_not_called(); build.assert_not_called()

    def test_parity_requires_unambiguous_regular_metadata(self):
        for attack in ("duplicate", "nonfinite", "array", "plan.json", "binding.json", "MODEL_MANIFEST.json"):
            with self.subTest(attack=attack), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                self.parity_plan_fixture(root)
                if attack == "duplicate":
                    path = root / "plan.json"
                    path.write_bytes(b'{"enabled":true,' + path.read_bytes().lstrip()[1:])
                    reason = "DUPLICATE_JSON_KEY"
                elif attack == "nonfinite":
                    path = root / "plan.json"
                    path.write_bytes(b'{"fixture":NaN,' + path.read_bytes().lstrip()[1:])
                    reason = "NONFINITE_JSON"
                elif attack == "array":
                    (root / "plan.json").write_bytes(b"[]")
                    reason = "PARITY_JSON_OBJECT_REQUIRED"
                else:
                    path = root / attack
                    saved = path.with_suffix(".saved")
                    path.rename(saved)
                    path.symlink_to(saved)
                    reason = "REGULAR_PARITY_JSON_INPUT"
                with patch.object(trainer, "verify_training_snapshot") as snapshot, \
                     self.assertRaisesRegex(ValueError, reason):
                    self.parity_fixture_run(root)
                snapshot.assert_not_called()

    def test_parity_cli_requires_and_reads_original_plan_before_ml_imports(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.parity_plan_fixture(root)
            arguments = ["--snapshot", str(root / "missing-snapshot"), "--candidate", "MERO",
                         "--model-dir", str(root / "models"), "--c11-runner", str(root / "runner"),
                         "--output", str(root / "must-not-be-created.json")]
            command = [sys.executable, "-I", "-S", "-B", str(Path(parity.__file__))]
            missing = subprocess.run(command + arguments, capture_output=True, text=True)
            self.assertEqual(missing.returncode, 2)
            self.assertIn("--plan, --binding", missing.stderr)
            arguments += ["--plan", str(root / "plan.json"), "--binding", str(root / "binding.json")]
            # The real CLI accepts the external metadata and reaches the
            # existing snapshot guard. -S provides no NumPy or Torch.
            accepted = subprocess.run(command + arguments, capture_output=True, text=True)
            self.assertNotEqual(accepted.returncode, 0)
            self.assertIn("REGULAR_TRAIN_DEV_SNAPSHOT_DIRECTORY", accepted.stderr)
            self.assertNotIn("ModuleNotFoundError", accepted.stderr)
            self.assertFalse((root / "must-not-be-created.json").exists())
            with patch.object(parity, "run") as run:
                parity.main(arguments)
            self.assertEqual(run.call_args.kwargs, {"plan_path": root / "plan.json", "binding_path": root / "binding.json"})

    def test_two_candidates_have_independent_one_shot_budgets(self):
        report = trainer.source_check()
        self.assertEqual(report["status"], "WAITING_FOR_VOXCPM_G3_SOURCE")
        self.assertFalse(report["training_enabled"])
        self.assertFalse(report["source_bundle_bound"])
        self.assertEqual(report["source_bundle_status"], "NOT_BOUND")
        plan = trainer.load_plan()
        self.assertEqual(plan["status"], "WAITING_FOR_VOXCPM_G3_SOURCE")
        self.assertFalse(plan["enabled"])
        self.assertEqual(plan["source_roles"], {
            "train": 6, "development": 2})
        self.assertEqual(plan["source_bundle"]["status"], "NOT_BOUND")
        self.assertFalse(plan["source_bundle"]["training_allowed"])
        self.assertEqual(plan["source_bundle"]["required_source_rows"], 96)
        self.assertEqual(plan["source_bundle"]["required_source_groups"],
                         {"train": 6, "development": 2})
        self.assertNotIn("artifacts", plan["source_bundle"])
        self.assertEqual(report["source_qualified_groups"]["train"], 0)
        self.assertEqual(report["source_qualified_groups"]["development"], 0)
        self.assertIsNone(report["source_bundle_sha256"])
        self.assertEqual(report["candidates"], ["MERO", "VOSEN"])
        self.assertEqual(report["optimizer_updates_per_candidate"], 192)
        self.assertEqual(report["training_forwards_per_candidate"], 384)
        self.assertEqual(report["model_parameters"], 43876)
        self.assertEqual(report["pack_bytes"], 216960)
        self.assertFalse(report["shared_parameters"])
        self.assertFalse(report["shared_optimizer"])
        self.assertEqual(report["training_runs_per_candidate"], 1)
        self.assertEqual(report["retries"], 0)
        self.assertFalse(report["promotion_allowed"])

    def test_pull_request_and_rerun_are_not_training_authority(self):
        plan = trainer.load_plan()
        with self.assertRaisesRegex(ValueError, "G3_MULTISOURCE_BUNDLE_NOT_READY"):
            trainer.guard(plan, env={}, event={})

    def test_voxcpm_source_requirement_is_unbound_and_legacy_bundle_is_absent(self):
        plan = trainer.load_plan()
        bundle = plan["source_bundle"]
        self.assertEqual(bundle["status"], "NOT_BOUND")
        self.assertEqual(bundle["required_source_schema"],
                         "english-kws-dual-track-v7-voice-clone-corpus-v1")
        self.assertEqual(bundle["required_source_rows"], 96)
        self.assertEqual(bundle["required_source_groups"], {"train": 6, "development": 2})
        self.assertEqual(bundle["required_observers"], ["qwen", "whisper", "parakeet", "phoneme"])
        self.assertEqual(bundle["model"]["quantization"], "Q8_0+AudioVAE-F16")
        self.assertEqual(plan["source_roles"], {
            "train": 6, "development": 2})
        self.assertEqual(plan["training_input"]["role_counts"], {"train": 6, "development": 2})
        self.assertEqual(bundle["generator"]["commit"],
                         "e5b89534e379c79b923c9969b79c3858d140bedb")
        self.assertEqual(bundle["model"]["repository"], "openbmb/VoxCPM1.5")
        self.assertEqual(bundle["model"]["license"], "Apache-2.0")
        self.assertIsNone(bundle["donor_reference"])
        self.assertFalse(bundle["training_allowed"])
        self.assertFalse(bundle["promotion_allowed"])
        self.assertNotIn("artifacts", bundle)
        self.assertEqual(plan["source_plan_sha256"], "0" * 64)
        with self.assertRaisesRegex(ValueError, "G3_MULTISOURCE_BUNDLE_NOT_READY"):
            trainer.guard(plan, env={}, event={})

    def make_bound_source_bundle(self):
        plan = trainer.load_plan()
        bundle = copy.deepcopy(plan["source_bundle"])
        bundle["status"] = "BOUND"
        bundle["source_plan_sha256"] = "a" * 64
        run = {
            "repository": trainer.REPO,
            "run_id": "46010000001",
            "commit": "f" * 40,
            "parent": plan["next_main_before"],
            "attempt": 1,
        }
        bundle["source_run"] = run
        groups, rows = [], []
        index = 0
        for role, count in (("train", 6), ("development", 2)):
            for group_index in range(count):
                group_id = f"{role}-{group_index}"
                speaker_id = f"synthetic-speaker-{role}-{group_index}"
                groups.append({
                    "source_group_id": group_id,
                    "source_speaker_id": speaker_id,
                    "lineage": {"reference_origin":"synthetic", "reference_pcm_sha256":trainer.ipa.digest(group_id),
                                "engine_package_sha256":trainer.ipa.digest("engine"), "parent_ids":[group_id],
                                "rights_ref":"fixture"},
                    "role": role,
                })
                for cell in bundle["required_source_cells"]:
                    rows.append({
                        "id": f"{group_id}-{cell}",
                        "source_group_id": group_id,
                        "source_speaker_id": speaker_id,
                        "role": role,
                        "cell_id": cell,
                        "pcm_path": f"audio/{index}.pcm",
                        "wav_path": f"audio/{index}.wav",
                        "pcm_sha256": f"{index + 1:064x}",
                        "wav_sha256": f"{index + 1001:064x}",
                        "pcm_samples": 16000,
                        "generation_status": "success",
                        "base_wav_sha256": f"{index + 2001:064x}",
                        "sample_rate": 16000,
                        "channels": 1,
                        "human_gold": False,
                        "training_allowed": False,
                    })
                    index += 1
        bundle["donor_reference"] = trainer.ipa.digest(groups)
        corpus = {
            "schema": bundle["required_source_schema"],
            "source_plan_sha256": bundle["source_plan_sha256"],
            "run": run,
            "source_groups": groups,
            "rows": rows,
            "candidate_ids": ["hey-vosen-v7", "hey-mero-v7"],
            "observers": bundle["required_observers"],
            "generator": bundle["generator"],
            "converter": bundle["converter"],
            "model_python": bundle["model_python"],
            "model": bundle["model"],
            "donor_reference": bundle["donor_reference"],
            "human_gold": False,
            "independent_human_speaker_identity_claimed": False,
            "calibration_locked_reference_bytes_opened": False,
            "training_allowed": False,
        }
        return plan, bundle, corpus

    def test_bound_voxcpm_source_contract_accepts_exact_96_row_6_2_corpus(self):
        plan, bundle, corpus = self.make_bound_source_bundle()
        result = trainer.verify_source_bundle_contract(bundle, corpus, plan)
        self.assertEqual(result["status"], "PASS_VOXCPM_G3_SOURCE_CONTRACT")
        self.assertEqual(result["source_rows"], 96)
        self.assertEqual(result["source_groups"], 8)
        self.assertEqual(result["role_counts"], {"train": 6, "development": 2})
        self.assertFalse(result["calibration_or_locked_test_opened"])
        self.assertFalse(result["training_authorized"])

    def test_bound_voxcpm_source_contract_rejects_wrong_schema_row_count_role_split_and_identity(self):
        plan, bundle, corpus = self.make_bound_source_bundle()
        wrong = copy.deepcopy(corpus)
        wrong["schema"] = "legacy-piper-corpus-v1"
        with self.assertRaisesRegex(ValueError, "VOXCPM_CORPUS_PROVENANCE_IDENTITY"):
            trainer.verify_source_bundle_contract(bundle, wrong, plan)

        wrong = copy.deepcopy(corpus)
        wrong["rows"].pop()
        with self.assertRaisesRegex(ValueError, "VOXCPM_EXACT_EIGHT_GROUP_96_ROW_DENOMINATOR"):
            trainer.verify_source_bundle_contract(bundle, wrong, plan)

        wrong = copy.deepcopy(corpus)
        wrong["source_groups"][0]["role"] = "calibration"
        with self.assertRaisesRegex(ValueError, "VOXCPM_EXACT_TRAIN_DEV_GROUP_SPLIT"):
            trainer.verify_source_bundle_contract(bundle, wrong, plan)

        wrong = copy.deepcopy(corpus)
        wrong["run"]["commit"] = "e" * 40
        with self.assertRaisesRegex(ValueError, "VOXCPM_SOURCE_RUN_IDENTITY"):
            trainer.verify_source_bundle_contract(bundle, wrong, plan)

    def test_bound_voxcpm_source_contract_rejects_duplicate_speakers_or_group_cells(self):
        plan, bundle, corpus = self.make_bound_source_bundle()
        wrong = copy.deepcopy(corpus)
        wrong["source_groups"][1]["source_speaker_id"] = wrong["source_groups"][0]["source_speaker_id"]
        for row in wrong["rows"]:
            if row["source_group_id"] == wrong["source_groups"][1]["source_group_id"]:
                row["source_speaker_id"] = wrong["source_groups"][1]["source_speaker_id"]
        with self.assertRaisesRegex(ValueError, "VOXCPM_UNIQUE_SOURCE_GROUP_AND_SPEAKER_IDENTITIES"):
            trainer.verify_source_bundle_contract(bundle, wrong, plan)

        wrong = copy.deepcopy(corpus)
        wrong["rows"][1]["cell_id"] = wrong["rows"][0]["cell_id"]
        with self.assertRaisesRegex(ValueError, "VOXCPM_DUPLICATE_GROUP_CELL"):
            trainer.verify_source_bundle_contract(bundle, wrong, plan)

    def test_exact_brand_pronunciations_and_separate_seeds(self):
        plan = trainer.load_plan()
        self.assertEqual(plan["candidates"]["VOSEN"]["ipa"], "/heɪ ˈvoʊ.sən/")
        self.assertEqual(plan["candidates"]["MERO"]["ipa"], "/heɪ ˈmɛroʊ/")
        self.assertNotEqual(plan["candidates"]["VOSEN"]["seed"], plan["candidates"]["MERO"]["seed"])
        self.assertEqual(plan["candidates"]["VOSEN"]["keyword_id"], 1)
        self.assertEqual(plan["candidates"]["MERO"]["keyword_id"], 2)



    def make_snapshot(self, root):
        plan = trainer.load_plan()
        candidate = "VOSEN"
        candidate_plan = plan["candidates"][candidate]
        root.mkdir(parents=True)
        groups = []
        rows = []
        files = []
        total_bytes = 0
        pcm = b"\x00\x00" * 6400
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(pcm)
        wav = wav_buffer.getvalue()
        for role, count in (("train", 6), ("development", 2)):
            for index in range(count):
                group_id = f"{role}-{index}"
                groups.append({
                    "source_group_id": group_id,
                    "source_speaker_id": "speaker-" + group_id,
                    "role": role,
                })
                for label, amount in ((1, 3), (0, 9)):
                    for item_index in range(amount):
                        row_id = f"{group_id}-{'pos' if label else 'neg'}-{item_index}"
                        pcm_path = f"audio/{row_id}.pcm"
                        wav_path = f"audio/{row_id}.wav"
                        (root / pcm_path).parent.mkdir(parents=True, exist_ok=True)
                        (root / pcm_path).write_bytes(pcm)
                        (root / wav_path).write_bytes(wav)
                        for name, raw in ((pcm_path, pcm), (wav_path, wav)):
                            files.append({"path": name, "bytes": len(raw), "sha256": trainer.sha(raw)})
                            total_bytes += len(raw)
                        rows.append({
                            "id": row_id,
                            "role": role,
                            "source_group_id": group_id,
                            "candidate_id": candidate_plan["candidate_id"],
                            "research_class": label,
                            "tier": "silver",
                            "optimizer_allowed": False,
                            "locked_test_sealed": False,
                            "training_eligible": role == "train",
                            "training_class": label if role == "train" else None,
                            "training_weight": 1.0 if role == "train" else 0.0,
                            "pcm_path": pcm_path,
                            "wav_path": wav_path,
                            "pcm_sha256": trainer.sha(pcm),
                            "wav_sha256": trainer.sha(wav),
                            "pcm_samples": 6400,
                        })
        source_run = {
            "repository": trainer.REPO,
            "run_id": "46010000001",
            "commit": "f" * 40,
            "parent": plan["next_main_before"],
            "attempt": 1,
            "source_bundle_sha256": plan["source_plan_sha256"],
        }
        manifest = {
            "schema": "english-kws-dual-track-v7-training-snapshot-manifest-v1",
            "candidate": candidate,
            "candidate_id": candidate_plan["candidate_id"],
            "phrase": candidate_plan["phrase"],
            "locale": "en-US",
            "ipa": candidate_plan["ipa"],
            "ctc_tokens": candidate_plan["token_labels"],
            "ctc_token_ids": candidate_plan["token_ids"],
            "source_plan_sha256": plan["source_plan_sha256"],
            "source_run": source_run,
            "source_groups": groups,
            "role_counts": {"train": 6, "development": 2},
            "rows": rows,
            "training_rows": 72,
            "development_rows": 24,
            "training_snapshot_allowed": True,
            "calibration_rows_included": False,
            "locked_test_rows_included": False,
            "calibration_labels_included": False,
            "locked_test_labels_included": False,
            "calibration_audio_included": False,
            "locked_test_audio_included": False,
            "optimizer_updates": 0,
            "kws_model_forwards": 0,
            "product_promotion_allowed": False,
        }
        manifest_raw = trainer.canonical(manifest) + b"\n"
        (root / "MANIFEST.json").write_bytes(manifest_raw)
        files.append({"path": "MANIFEST.json", "bytes": len(manifest_raw),
                      "sha256": trainer.sha(manifest_raw)})
        total_bytes += len(manifest_raw)
        files.sort(key=lambda item: item["path"])
        inventory = {
            "schema": "english-kws-dual-track-v7-training-snapshot-files-v1",
            "candidate": candidate,
            "files": files,
        }
        inventory_raw = trainer.canonical(inventory) + b"\n"
        (root / "FILES.json").write_bytes(inventory_raw)
        snapshot = {
            "schema": "english-kws-dual-track-v7-training-snapshot-v1",
            "candidate": candidate,
            "candidate_id": candidate_plan["candidate_id"],
            "source_run": source_run,
            "source_plan_sha256": plan["source_plan_sha256"],
            "source_candidate_manifest_sha256": "a" * 64,
            "source_packet_files_manifest_sha256": "b" * 64,
            "manifest_sha256": trainer.sha(manifest_raw),
            "files_manifest_sha256": trainer.sha(inventory_raw),
            "file_count": len(files),
            "verified_bytes": total_bytes,
            "training_rows": 72,
            "development_rows": 24,
            "role_counts": {"train": 6, "development": 2},
            "calibration_rows_included": False,
            "locked_test_rows_included": False,
            "calibration_labels_included": False,
            "locked_test_labels_included": False,
            "calibration_audio_included": False,
            "locked_test_audio_included": False,
            "locked_test_access_in_training_job": False,
            "optimizer_updates": 0,
            "kws_model_forwards": 0,
            "product_promotion_allowed": False,
        }
        (root / "SNAPSHOT.json").write_bytes(trainer.canonical(snapshot) + b"\n")
        return manifest, inventory, snapshot

    def test_valid_candidate_snapshot_reads_only_train_and_development(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "VOSEN"
            manifest, inventory, snapshot = self.make_snapshot(root)
            verified, identity = trainer.verify_training_snapshot(root, "VOSEN", trainer.load_plan())
            self.assertEqual(len(verified["rows"]), 96)
            self.assertEqual({row["role"] for row in verified["rows"]}, {"train", "development"})
            self.assertEqual(identity["training_rows"], 72)
            self.assertEqual(identity["development_rows"], 24)
            self.assertEqual(trainer.read_pcm(verified["rows"][0], root), b"\x00\x00" * 6400)

    def test_locked_test_row_is_rejected_before_any_locked_audio_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "VOSEN"
            manifest, inventory, snapshot = self.make_snapshot(root)
            locked = dict(manifest["rows"][0])
            locked.update({
                "id": "locked-secret",
                "role": "locked-test",
                "source_group_id": "locked-0",
                "pcm_path": "audio/locked-secret.pcm",
                "wav_path": "audio/locked-secret.wav",
                "training_eligible": False,
                "training_class": None,
                "training_weight": 0.0,
            })
            manifest["rows"].append(locked)
            raw = trainer.canonical(manifest) + b"\n"
            (root / "MANIFEST.json").write_bytes(raw)
            snapshot["manifest_sha256"] = trainer.sha(raw)
            (root / "SNAPSHOT.json").write_bytes(trainer.canonical(snapshot) + b"\n")
            with self.assertRaisesRegex(ValueError, "NO_CALIBRATION_OR_LOCKED_ROWS_IN_TRAINING_SNAPSHOT"):
                trainer.verify_training_snapshot(root, "VOSEN", trainer.load_plan())
            self.assertFalse((root / "audio/locked-secret.pcm").exists())

    def test_extra_locked_audio_path_is_rejected_before_file_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "VOSEN"
            manifest, inventory, snapshot = self.make_snapshot(root)
            inventory["files"].append({
                "path": "audio/locked-secret.pcm",
                "bytes": 1,
                "sha256": trainer.sha(b"x"),
            })
            inventory["files"].sort(key=lambda item: item["path"])
            raw = trainer.canonical(inventory) + b"\n"
            (root / "FILES.json").write_bytes(raw)
            snapshot["files_manifest_sha256"] = trainer.sha(raw)
            snapshot["file_count"] = len(inventory["files"])
            (root / "SNAPSHOT.json").write_bytes(trainer.canonical(snapshot) + b"\n")
            with self.assertRaisesRegex(ValueError, "NO_EXTRA_OR_MISSING_TRAIN_DEV_FILES"):
                trainer.verify_training_snapshot(root, "VOSEN", trainer.load_plan())
            self.assertFalse((root / "audio/locked-secret.pcm").exists())


class PrefixTailAdmissionTests(unittest.TestCase):
    def test_crossed_quartet_metadata_contract(self):
        # Keep the pinned CI workflow byte-identical; this existing source-only
        # training suite owns the new prospective admission contract.
        path = ROOT / "research/english_kws_v7/prefix_tail/test_contract.py"
        flags = ["-I", "-S", "-B"] + (["-" + "O" * sys.flags.optimize] if sys.flags.optimize else [])
        subprocess.run([sys.executable, *flags, str(path), "-v"], check=True, timeout=60)

    def test_reviewed_source_packet_byte_bridge(self):
        path = ROOT / "research/english_kws_v7/prefix_tail/test_source_packet.py"
        flags = ["-I", "-S", "-B"] + (["-" + "O" * sys.flags.optimize] if sys.flags.optimize else [])
        subprocess.run([sys.executable, *flags, str(path), "-v"], check=True, timeout=90)


if __name__ == "__main__":
    unittest.main()
