"""Pure-byte fixtures for V7 candidate-relative admission; no model calls."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "automation"))
import english_kws_dual_track_v7_silver as v7
import english_kws_dual_track_v7_admit as v7cli
import english_kws_dual_track_v7_train as v7trainer

PROFILE = json.loads((ROOT / "configs/research/english-pronunciation-profile-20261115.json").read_text())


def phone_tokens(row):
    if row["cell_id"].startswith("vosen"):
        return ["h", "eɪ", "v", "oʊ", "s", "ə", "n"]
    if row["cell_id"].startswith("mero"):
        return ["h", "eɪ", "m", "ɛ", "ɹ", "oʊ"]
    if row["cell_id"] == "bosen-s":
        return ["h", "eɪ", "b", "oʊ", "s", "ə", "n"]
    if row["cell_id"] == "bosen-z":
        return ["h", "eɪ", "b", "oʊ", "z", "ə", "n"]
    if row["cell_id"] == "memo":
        return ["h", "eɪ", "m", "ɛ", "m", "oʊ"]
    if row["cell_id"] == "nero":
        return ["h", "eɪ", "n", "ɛ", "ɹ", "oʊ"]
    return ["h", "ə", "l", "oʊ"]


class V7AdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.groups = []
        for index in range(8):
            role = "train" if index < 6 else "development"
            cls.groups.append({
                "source_group_id": "kokoro-voice-" + str(index),
                "source_speaker_id": "kokoro-voice-" + str(index),
                "source_speaker_index": index,
                "voice_family": "kokoro-82m-voice-" + str(1000 + index),
                "role": role,
            })
        cls.plan = {
            "execution_stage": "G2_SOURCE_GENERATION_AND_BLIND_OBSERVATION_ONLY",
            "source_count": 96,
            "candidate_ids": ["hey-vosen-v7", "hey-mero-v7"],
            "observer_providers": ["qwen", "whisper", "parakeet", "phoneme"],
            "source_role_counts": {"train": 6, "development": 2},
            "positive_min_samples": 6400,
            "positive_max_samples": 28672,
            "source_plan_sha256": "a" * 64,
            "recipe_sha256": "b" * 64,
            "training_allowed": False,
            "promotion_allowed": False,
            "new_kws_calls": 0,
            "optimizer_updates": 0,
        }
        cls.corpus, cls.evidence = cls.make_packet()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @classmethod
    def make_packet(cls):
        rows = []
        evidence_rows = []
        for group in cls.groups:
            for cell_id, (text, requested_class, kind, raw_ipa, length_scale, labels) in v7.EXPECTED_CELLS.items():
                index = len(rows)
                pcm = struct.pack("<7200h", *([1000 + index] * 7200))
                pcm_path = "source/audio/item-" + str(index) + "/audio-16k.pcm"
                wav_path = "source/audio/item-" + str(index) + "/audio-16k.wav"
                wav_buffer = io.BytesIO()
                with wave.open(wav_buffer, "wb") as stream:
                    stream.setparams((1, 2, 16000, 7200, "NONE", "not compressed"))
                    stream.writeframes(pcm)
                wav = wav_buffer.getvalue()
                folder = cls.root / ("source/audio/item-" + str(index))
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "audio-16k.pcm").write_bytes(pcm)
                (folder / "audio-16k.wav").write_bytes(wav)
                row = {
                    **group,
                    "id": "item-" + str(index),
                    "request_sha256": "d" * 64,
                    "base_wav_sha256": v7.sha(wav),
                    "training_allowed": False,
                    "human_gold": False,
                    "cell_id": cell_id,
                    "requested_text": text,
                    "requested_class": requested_class,
                    "pronunciation_hypothesis": ("vosen-us-s-v7" if requested_class == 1 else
                                                 "mero-us-eh-v7" if requested_class == 2 else
                                                 "contrast-negative-v7" if kind == "contrast-negative" else
                                                 "ordinary-negative-v7"),
                    "kind": kind,
                    "length_scale": length_scale,
                    "raw_phonemes": raw_ipa,
                    "candidate_labels": labels,
                    "generation_status": "success",
                    "pcm_path": pcm_path,
                    "wav_path": wav_path,
                    "pcm_sha256": v7.sha(pcm),
                    "wav_sha256": v7.sha(wav),
                    "pcm_samples": 7200,
                    "sample_rate": 16000,
                    "channels": 1,
                }
                rows.append(row)
                packet = {"id": row["id"], "observations": [], "phone_observation": None}
                for provider in ("qwen", "whisper", "parakeet", "phoneme"):
                    capture = {
                        **v7.observer_identity(provider),
                        "schema": v7.CAPTURE_SCHEMA,
                        "id": row["id"],
                        "source_pcm_sha256": row["pcm_sha256"],
                        "source_wav_sha256": row["wav_sha256"],
                        "source_samples": row["pcm_samples"],
                        "status": "success",
                        "target_conditioned": False,
                        "input_coverage_complete": True,
                        "decoder_output_complete": True,
                    }
                    if provider == "phoneme":
                        capture["phone_tokens"] = phone_tokens(row)
                    else:
                        capture["raw_text"] = row["requested_text"]
                    capture_path = "evidence/" + provider + "/" + row["id"] + "/CAPTURE.json"
                    capture_file = cls.root / capture_path
                    capture_file.parent.mkdir(parents=True, exist_ok=True)
                    raw = v7.canonical(capture)
                    capture_file.write_bytes(raw)
                    observation = capture | {
                        "capture_path": capture_path,
                        "capture_sha256": v7.sha(raw),
                    }
                    if provider == "phoneme":
                        packet["phone_observation"] = observation
                    else:
                        packet["observations"].append(observation)
                evidence_rows.append(packet)
        corpus = {
            "schema": v7.CORPUS_SCHEMA,
            "recipe_sha256": "b" * 64,
            "preflight_sha256": "c" * 64,
            "declared_count": 96,
            "valid_count": 96,
            "source_groups": cls.groups,
            "rows": rows,
            "human_gold": False,
        }
        evidence = {
            "schema": v7.EVIDENCE_SCHEMA,
            "rows": evidence_rows,
            "human_gold": False,
            "new_model_calls_during_join": 0,
            "optimizer_updates": 0,
        }
        return corpus, evidence

    def setUp(self):
        self.corpus = copy.deepcopy(self.corpus)
        self.evidence = copy.deepcopy(self.evidence)
        self.plan = copy.deepcopy(self.plan)

    def test_whisper_identity_matches_locked_g2_observer_capture(self):
        self.assertEqual(v7.observer_identity("whisper"), {
            "recognizer_id": "whisper",
            "model_family": "whisper",
            "model_sha256": "9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794",
            "decode_config_sha256": "decf60e4d24bb415c92c936a3adb0f51335f28b36dcf78f7ea7ab64f76c10ab4",
        })

    def test_exact_candidate_relative_manifests_and_split(self):
        result = v7.build_admission(self.corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan)
        self.assertTrue(result["summary"]["data_admitted"])
        self.assertFalse(result["summary"]["training_authorized"])
        for candidate in v7.CANDIDATES:
            manifest = result["candidate_manifests"][candidate]
            self.assertTrue(manifest["training_snapshot_allowed"])
            self.assertEqual(manifest["balanced_groups_by_role"], self.plan["source_role_counts"])
            self.assertEqual(len(manifest["rows"]), 96)
            self.assertEqual(manifest["ctc_token_ids"], [1, 2, 3])
            self.assertFalse(manifest["optimizer_allowed"])
            self.assertTrue(manifest["locked_test_sealed_from_training_and_mining"])
            self.assertTrue(all(not row["optimizer_allowed"] for row in manifest["rows"]))

    def test_one_failed_source_is_unknown_without_retry_and_other_groups_remain_usable(self):
        self.corpus["rows"][0].update(generation_status="FAILED_NO_RETRY",
            pcm_path=None, wav_path=None, pcm_sha256=None, wav_sha256=None, pcm_samples=None)
        self.corpus["valid_count"] -= 1
        self.evidence["rows"][0]["observations"] = []
        self.evidence["rows"][0]["phone_observation"] = None
        result = v7.build_admission(self.corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan)
        row = next(item for item in result["candidate_manifests"]["VOSEN"]["rows"]
                   if item["id"] == "item-0")
        self.assertEqual(row["tier"], "unknown")
        self.assertEqual(row["reason"], "SOURCE_NOT_VALID_NO_RETRY")
        self.assertTrue(result["candidate_manifests"]["VOSEN"]["training_snapshot_allowed"])

    def test_missing_observer_quarantines_only_that_row(self):
        self.evidence["rows"][0]["observations"].pop()
        result = v7.build_admission(self.corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan)
        row = next(item for item in result["candidate_manifests"]["VOSEN"]["rows"]
                   if item["id"] == "item-0")
        self.assertEqual(row["tier"], "unknown")
        self.assertEqual(row["reason"], "MISSING_OR_INCOMPLETE_ASR")
        self.assertTrue(result["candidate_manifests"]["VOSEN"]["training_snapshot_allowed"])

    def test_other_brand_phrase_is_candidate_relative_cross_trigger_negative(self):
        result = v7.build_admission(self.corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan)
        rows_vosen = {row["cell_id"]: row for row in result["candidate_manifests"]["VOSEN"]["rows"]}
        rows_mero = {row["cell_id"]: row for row in result["candidate_manifests"]["MERO"]["rows"]}
        self.assertEqual(rows_vosen["vosen-slow"]["research_class"], 1)
        self.assertEqual(rows_vosen["mero-slow"]["research_class"], 0)
        self.assertEqual(rows_mero["mero-slow"]["research_class"], 1)
        self.assertEqual(rows_mero["vosen-slow"]["research_class"], 0)
        self.assertEqual(rows_vosen["mero-slow"]["reason"], "OTHER_BRAND_CROSS_TRIGGER_NEGATIVE")

    def test_development_never_enters_optimizer_and_reserved_roles_are_absent(self):
        result = v7.build_admission(self.corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan)
        for candidate in v7.CANDIDATES:
            for row in result["candidate_manifests"][candidate]["rows"]:
                if row["role"] == "train":
                    self.assertTrue(row["training_eligible"])
                    self.assertFalse(row["optimizer_allowed"])
                else:
                    self.assertFalse(row["training_eligible"])
                    self.assertFalse(row["optimizer_allowed"])
                    self.assertIsNone(row["training_class"])
                    self.assertEqual(row["training_weight"], 0.0)

    def test_vosen_voiced_z_and_legacy_mero_are_unknown_not_negative(self):
        row = self.corpus["rows"][0]
        self.assertEqual(v7.decide_candidate(
            row, "VOSEN", ["Hey Vozen.", "Hey Vozen.", "Hey Vozen."],
            ["h", "eɪ", "v", "oʊ", "z", "ə", "n"])[0], "unknown")
        row = self.corpus["rows"][3]
        self.assertEqual(v7.decide_candidate(
            row, "MERO", ["Hey Meero.", "Hey Meero.", "Hey Meero."],
            ["h", "eɪ", "m", "iː", "r", "oʊ"])[0], "unknown")

    def test_bosen_substitution_requires_matching_observed_sequence(self):
        for cell in ("bosen-s", "bosen-z"):
            row = next(row for row in self.corpus["rows"] if row["cell_id"] == cell)
            for observed in ("bosen-s", "bosen-z"):
                with self.subTest(request=cell, observed=observed):
                    decision = v7.decide_candidate(row, "VOSEN", ["Hey Bosen"] * 3,
                                                   phone_tokens({"cell_id": observed}))
                    self.assertEqual(decision[:2], ("silver", 0) if cell == observed else ("unknown", None))

    def test_every_train_dev_input_uses_the_same_inclusive_sample_window(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for n in (6399, 6400, 28672, 28673, 32000):
                pcm = b"\0\0" * n
                with wave.open(str(root / "sample.wav"), "wb") as stream:
                    stream.setparams((1, 2, 16000, n, "NONE", "not compressed"))
                    stream.writeframes(pcm)
                (root / "sample.pcm").write_bytes(pcm)
                row = dict(pcm_path="sample.pcm", wav_path="sample.wav", pcm_sha256=v7.sha(pcm),
                           wav_sha256=v7.sha((root / "sample.wav").read_bytes()), sample_rate=16000,
                           channels=1, kind="ordinary-negative", pcm_samples=n)
                for reader in (v7.verify_pcm, v7trainer.read_pcm):
                    with self.subTest(samples=n, reader=reader.__name__):
                        if 6400 <= n <= 28672:
                            self.assertEqual(reader(row, root), pcm)
                        else:
                            with self.assertRaisesRegex(ValueError, "MODEL_INPUT_GEOMETRY"):
                                reader(row, root)

    def test_tempo_derivatives_alone_do_not_balance_a_positive_group(self):
        for row in self.corpus["rows"][:3]:
            row["base_wav_sha256"] = self.corpus["rows"][0]["base_wav_sha256"]
        result = v7.build_admission(self.corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan)
        self.assertFalse(result["candidate_manifests"]["VOSEN"]["training_snapshot_allowed"])
        self.assertTrue(result["candidate_manifests"]["MERO"]["training_snapshot_allowed"])

    def test_packet_entry_and_reviewed_release_use_independent_hashes(self):
        from contextlib import redirect_stdout
        from shutil import copytree
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            packet = root / "packet"
            copytree(self.root, packet)
            train_plan = v7trainer.load_plan()
            bundle = copy.deepcopy(train_plan["source_bundle"])
            run = {"repository": v7trainer.REPO, "run_id": "100", "commit": "3" * 40,
                   "parent": "2" * 40, "attempt": 1}
            mode = "research-uint32-seed"
            bundle.update(status="BOUND", source_run=run, source_plan_sha256=self.plan["source_plan_sha256"],
                          runtime_mode=mode, tts_binary_sha256="5" * 64)
            self.plan["source_bundle"] = bundle
            model = bundle["model"]
            prep = {"model_repository": model["repository"], "model_revision": model["revision"],
                    "model_files_sha256": model["files"], "model_license": model["license"],
                    "quantization": model["quantization"], "training_allowed": False,
                    "model_python_repository": bundle["model_python"]["repository"],
                    "model_python_commit": bundle["model_python"]["commit"],
                    "model_python_audio_vae_sha256": bundle["model_python"]["audio_vae_sha256"],
                    "converter_script_sha256": "9be782fc1908f0d4a733005b2534f927ad1e02a0af97b5581a61cc6077a9e84c",
                    "model_gguf_sha256": v7trainer.ORIGINAL_Q8_SHA256, "tts_binary_sha256": bundle["tts_binary_sha256"],
                    "runtime_mode":mode, "upstream_tts_source_sha256":v7trainer.UPSTREAM_TTS_SOURCE_SHA256,
                    **v7trainer.RUNTIME_VARIANTS[mode]}
            for prefix, key in (("runtime", "generator"), ("converter", "converter")):
                prep.update({prefix + "_" + k: bundle[key][k] for k in ("repository", "commit", "license")})
            prep_raw = v7.canonical(prep)
            (packet / "MODEL_PREPARATION.json").write_bytes(prep_raw)
            self.corpus.update(
                {k: bundle[k] for k in ("generator", "converter", "model_python", "model", "donor_reference")})
            self.corpus.update(
                training_allowed=False, independent_human_speaker_identity_claimed=False,
                calibration_locked_reference_bytes_opened=False, run=run, candidate_ids=self.plan["candidate_ids"],
                observers=self.plan["observer_providers"], source_plan_sha256=self.plan["source_plan_sha256"],
                model_preparation_sha256=v7.sha(prep_raw), model_gguf_sha256=prep["model_gguf_sha256"],
                tts_binary_sha256=prep["tts_binary_sha256"], runtime_mode=mode)
            (packet / "bases").mkdir()
            for row in self.corpus["rows"]:
                base_id = row["id"]
                row["base_id"] = base_id
                wav = (packet / row["wav_path"]).read_bytes()
                (packet / "bases" / (base_id + ".wav")).write_bytes(wav)
                native = {"base_id": base_id, "donor_id": row["source_group_id"], "donor_role": row["role"],
                          "requested_text": row["requested_text"], "base_wav_sha256": v7.sha(wav),
                          "base_wav_bytes": len(wav), "native_attempts": 1, "native_returned": True,
                          "model_path_sha256": prep["model_gguf_sha256"], "runtime_commit": bundle["generator"]["commit"]}
                native.update(runtime_mode=mode, tts_binary_sha256=bundle["tts_binary_sha256"], seed=700,
                              native_decode_stderr_line='V7_DECODE {"seed":700,"target_tokens":7,"max_frames":80,'
                              '"generated_frames":17,"stop_step":16,"reached_frame_limit":false,"stop_ignored":false}')
                (packet / "bases" / (base_id + ".returned.json")).write_bytes(v7.canonical(native))
            for name, value in (("CORPUS_MANIFEST", self.corpus), ("EXECUTION_PLAN", self.plan),
                                ("MACHINE_EVIDENCE", self.evidence)):
                (packet / (name + ".json")).write_bytes(v7.canonical(value))
            files = []
            for path in sorted(p for p in packet.rglob("*") if p.is_file()):
                raw = path.read_bytes()
                files.append({"path":path.relative_to(packet).as_posix(),"bytes":len(raw),"sha256":v7.sha(raw)})
            (packet / "FILES.json").write_bytes(v7.canonical({"schema":"english-kws-dual-track-v7-files-v1",
                                                               "files": files}))
            with redirect_stdout(io.StringIO()):
                gate = v7cli.run(packet, root / "admission", root / "snapshots")
            self.assertTrue(gate["data_admitted"])
            self.assertFalse(gate["training_authorized"])
            self.assertEqual(gate["source_contract"]["model_preparation_sha256"], v7.sha(prep_raw))

            confirmation = root / "confirmation.json"
            receipt = {"schema":"english-kws-v7-synthetic-confirmation-v1", "synthetic_only":True,
                       "observation_blindness_verified":True, "contrast_diagnostic_passed":True,
                       "native_observer_returns":48, "human_naturalness":"NOT_EVALUATED",
                       "runtime_mode":mode, "tts_binary_sha256":bundle["tts_binary_sha256"],
                       "product_promotion_allowed":False, "candidates":{k: {"rows":6,"three_asr_hits":6,
                       "phone_hits":6,"source_groups":2} for k in v7.CANDIDATES}}
            confirmation.write_bytes(v7.canonical(receipt))
            release = {"runtime_mode":mode, "tts_binary_sha256":bundle["tts_binary_sha256"],
                       "confirmation_receipt_sha256":v7.sha(confirmation.read_bytes()),
                       "packet_files_sha256":gate["packet_files_manifest_sha256"],
                       "snapshots":{k:v7.sha((root/"snapshots"/k/"SNAPSHOT.json").read_bytes())
                                    for k in v7.CANDIDATES}}
            train_plan.update(enabled=True, status="READY_FOR_MULTISOURCE_G3", source_bundle=bundle,
                              next_main_before="6"*40, research_release=release,
                              source_plan_sha256=self.plan["source_plan_sha256"])
            train_plan["execution"]["enabled"] = True
            v7trainer.validate_training_plan(train_plan)
            v7trainer.verify_confirmation(confirmation, release)
            env = {"GITHUB_ACTIONS":"true","GITHUB_REPOSITORY":v7trainer.REPO,"GITHUB_EVENT_NAME":"push",
                   "GITHUB_REF":"refs/heads/main","GITHUB_RUN_ATTEMPT":"1","GITHUB_SHA":"7"*40,"GITHUB_RUN_ID":"200"}
            event = {"before":"6"*40, "after":"7"*40, "ref":"refs/heads/main", "forced":False,
                     "deleted":False, "repository":{"full_name":v7trainer.REPO,"private":False}}
            self.assertEqual(v7trainer.guard(train_plan, env, event)["run_id"], 200)
            for candidate in v7.CANDIDATES:
                manifest, _ = v7trainer.verify_training_snapshot(root / "snapshots" / candidate, candidate, train_plan)
                self.assertEqual(len(manifest["rows"]), 96)
            release["snapshots"]["MERO"] = release["snapshots"]["VOSEN"]
            with self.assertRaisesRegex(ValueError, "REGISTERED_SOURCE_PACKET_AND_SNAPSHOT"):
                v7trainer.verify_training_snapshot(root / "snapshots" / "MERO", "MERO", train_plan)
            receipt["native_observer_returns"] = 47
            confirmation.write_bytes(v7.canonical(receipt))
            with self.assertRaisesRegex(ValueError, "CONFIRMED_NEW_SYNTHETIC_ONLY_BATCH_REQUIRED"):
                v7trainer.verify_confirmation(confirmation, release)
            native["seed"] = 701
            with self.assertRaisesRegex(ValueError, "ACTUAL_SEEDED_CLI_GENERATION_FACTS"):
                v7cli.verify_native_mode(native, self.corpus)
            native["runtime_mode"] = "upstream-random-device"
            original = dict(self.corpus, runtime_mode="upstream-random-device")
            with self.assertRaisesRegex(ValueError, "UPSTREAM_RUNTIME_HAS_NO_SEED_RECEIPT"):
                v7cli.verify_native_mode(native, original)
            native.update(seed=None, native_decode_stderr_line=None)
            v7cli.verify_native_mode(native, original)
            self.corpus["converter"] = self.corpus["model_python"]
            (packet / "CORPUS_MANIFEST.json").write_bytes(v7.canonical(self.corpus))
            with self.assertRaisesRegex(ValueError, "CORPUS_PROVENANCE_IDENTITY"):
                v7cli.run(packet, root / "bad")
            self.assertFalse((root / "bad").exists())
            self.corpus["converter"] = bundle["converter"]
            prep["converter_script_sha256"] = "0" * 64
            raw = v7.canonical(prep)
            (packet / "MODEL_PREPARATION.json").write_bytes(raw)
            self.corpus["model_preparation_sha256"] = v7.sha(raw)
            (packet / "CORPUS_MANIFEST.json").write_bytes(v7.canonical(self.corpus))
            with self.assertRaisesRegex(ValueError,"MODEL_PREPARATION_PIN_MISMATCH"):
                v7cli.run(packet, root / "bad")
            self.assertFalse((root / "bad").exists())

    def test_two_asr_votes_are_weak_only_with_matching_independent_phone(self):
        row = self.corpus["rows"][0]
        tier, label, reason, observed = v7.decide_candidate(
            row, "VOSEN", ["Hey Vosen.", "Hey Vosen.", "something else"],
            ["h", "eɪ", "v", "oʊ", "s", "ə", "n"])
        self.assertEqual((tier, label), ("weak", 1))
        self.assertEqual(reason, "JOINT_ASR_AND_PHONE_TARGET_SUPPORT")

    def test_conflicting_other_keyword_vetoes_two_votes(self):
        row = self.corpus["rows"][0]
        tier, label, _, _ = v7.decide_candidate(
            row, "VOSEN", ["Hey Vosen.", "Hey Vosen.", "Hey Mero."],
            ["h", "eɪ", "v", "oʊ", "s", "ə", "n"])
        self.assertEqual((tier, label), ("unknown", None))

    def test_phone_candidate_is_not_confused_by_voicing(self):
        self.assertEqual(v7.phone_candidate(["h", "eɪ", "v", "oʊ", "s", "ə", "n"]), "VOSEN")
        self.assertIsNone(v7.phone_candidate(["h", "eɪ", "v", "oʊ", "z", "ə", "n"]))

    def test_invalid_positive_geometry_is_rejected(self):
        row = copy.deepcopy(self.corpus["rows"][0])
        pcm = struct.pack("<400h", *([1000] * 400))
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as stream:
            stream.setparams((1, 2, 16000, 400, "NONE", "not compressed"))
            stream.writeframes(pcm)
        wav = wav_buffer.getvalue()
        folder = self.root / "source/audio/short-positive"
        folder.mkdir(parents=True, exist_ok=True)
        pcm_path = folder / "audio-16k.pcm"
        wav_path = folder / "audio-16k.wav"
        pcm_path.write_bytes(pcm)
        wav_path.write_bytes(wav)
        row.update(pcm_path="source/audio/short-positive/audio-16k.pcm",
                   wav_path="source/audio/short-positive/audio-16k.wav",
                   pcm_samples=400, pcm_sha256=v7.sha(pcm), wav_sha256=v7.sha(wav))
        with self.assertRaisesRegex(ValueError, "MODEL_INPUT_GEOMETRY"):
            v7.verify_pcm(row, self.root)

    def test_admission_cli_readiness_builder_emits_candidate_hashes_and_tier_counts(self):
        corpus = copy.deepcopy(self.corpus)
        corpus["run"] = {
            "repository": "jiying2007/kws-data",
            "run_id": "46000882374",
            "sha": "5902f1f8d4fdc8096a864eb5d814c253d6f58ff2",
            "event": "push",
            "ref": "refs/heads/main",
            "attempt": "1",
        }
        joined = v7.build_admission(corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan)
        gate = v7cli.build_readiness(joined, {
            "files_manifest_sha256": "a" * 64,
            "file_count": 723,
            "verified_bytes": 123456,
        })
        self.assertTrue(gate["data_admitted"])
        self.assertFalse(gate["training_authorized"])
        self.assertEqual(gate["source_run"]["run_id"], "46000882374")
        for candidate in v7.CANDIDATES:
            item = gate["candidate_manifests"][candidate]
            self.assertTrue(item["training_snapshot_allowed"])
            self.assertEqual(item["balanced_groups_by_role"], self.plan["source_role_counts"])
            self.assertEqual(sum(item["tier_counts"].values()), 96)
            self.assertEqual(len(item["sha256"]), 64)

    def test_training_snapshots_contain_only_candidate_train_and_development_bytes(self):
        corpus = copy.deepcopy(self.corpus)
        source_plan_sha256 = self.plan["source_plan_sha256"]
        training_plan = v7trainer.load_plan()
        training_plan["source_plan_sha256"] = source_plan_sha256
        source_run = {
            "repository": "jiying2007/kws-data",
            "run_id": "46000882374",
            "commit": "f" * 40,
            "parent": training_plan["next_main_before"],
            "attempt": 1,
            "source_bundle_sha256": source_plan_sha256,
        }
        corpus["run"] = source_run
        evidence = copy.deepcopy(self.evidence)
        reserved = {group["source_group_id"] for group in self.groups
                    if group["role"] in ("calibration", "locked-test")}
        for row in corpus["rows"]:
            if row["source_group_id"] not in reserved:
                continue
            for key in ("pcm_path", "wav_path"):
                path = self.root / row[key]
                if path.exists():
                    path.unlink()
        for packet_row in evidence["rows"]:
            source_row = next(item for item in corpus["rows"] if item["id"] == packet_row["id"])
            if source_row["source_group_id"] not in reserved:
                continue
            for observation in packet_row["observations"]:
                path = self.root / observation["capture_path"]
                if path.exists():
                    path.unlink()
            phone = packet_row["phone_observation"]
            if phone:
                path = self.root / phone["capture_path"]
                if path.exists():
                    path.unlink()
        joined = v7.build_admission(
            corpus, evidence, self.root, profile=PROFILE, plan=self.plan,
            open_roles=("train", "development"))
        identity = {
            "files_manifest_sha256": "a" * 64,
            "file_count": 723,
            "verified_bytes": 123456,
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "snapshots"
            snapshots = v7cli.build_training_snapshots(self.root, root, joined, identity)
            self.assertEqual(set(snapshots), set(v7.CANDIDATES))
            for candidate in v7.CANDIDATES:
                directory = root / candidate
                snapshot = json.loads((directory / "SNAPSHOT.json").read_bytes())
                manifest = json.loads((directory / "MANIFEST.json").read_bytes())
                files = json.loads((directory / "FILES.json").read_bytes())
                self.assertEqual(snapshot["candidate"], candidate)
                self.assertEqual(snapshot["role_counts"], {"train": 6, "development": 2})
                self.assertFalse(snapshot["calibration_audio_included"])
                self.assertFalse(snapshot["locked_test_audio_included"])
                self.assertFalse(snapshot["calibration_labels_included"])
                self.assertFalse(snapshot["locked_test_labels_included"])
                self.assertEqual({row["role"] for row in manifest["rows"]},
                                 {"train", "development"})
                self.assertEqual(len(manifest["source_groups"]), 8)
                self.assertTrue(all("evidence_refs" not in row for row in manifest["rows"]))
                self.assertTrue(all("locked" not in item["path"].lower()
                                    and "calibration" not in item["path"].lower()
                                    for item in files["files"]))
                self.assertEqual(snapshot["file_count"], len(files["files"]))
                self.assertEqual(snapshot["files_manifest_sha256"],
                                 v7.sha((directory / "FILES.json").read_bytes()))
                self.assertEqual(snapshot["manifest_sha256"],
                                 v7.sha((directory / "MANIFEST.json").read_bytes()))
                self.assertFalse((directory / "MACHINE_EVIDENCE.json").exists())
                self.assertFalse((directory / "CORPUS_MANIFEST.json").exists())

                # Exercise the real admission -> candidate snapshot -> trainer
                # verifier handoff with the exact source identity, not only JSON shape.
                verified, identity = v7trainer.verify_training_snapshot(
                    directory, candidate, training_plan)
                self.assertEqual(verified["candidate"], candidate)
                self.assertEqual(len(verified["rows"]), 96)
                self.assertEqual(identity["training_rows"], 72)
                self.assertEqual(identity["development_rows"], 24)
                self.assertEqual(identity["source_run"], source_run)
                self.assertEqual(identity["role_counts"], {"train": 6, "development": 2})
                other_candidate = "MERO" if candidate == "VOSEN" else "VOSEN"
                with self.assertRaisesRegex(ValueError, "EXACT_CANDIDATE_TRAIN_DEV_SNAPSHOT"):
                    v7trainer.verify_training_snapshot(directory, other_candidate, training_plan)

    def test_g3_admission_roles_are_strictly_train_dev_only(self):
        with self.assertRaisesRegex(ValueError, "AUTHORIZED_ADMISSION_ROLES"):
            v7.build_admission(
                self.corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan,
                open_roles=("train", "development", "calibration"))
        result = v7.build_admission(
            self.corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan,
            open_roles=("train", "development"))
        for candidate in v7.CANDIDATES:
            manifest = result["candidate_manifests"][candidate]
            self.assertEqual(manifest["balanced_groups_by_role"],
                             {"train": 6, "development": 2})
            self.assertTrue(all(row["role"] in ("train", "development")
                                for row in manifest["rows"]))
            self.assertTrue(all("pcm_path" in row and "wav_path" in row
                                for row in manifest["rows"]))

    def test_packet_inventory_authenticates_train_dev_and_never_opens_reserved_files(self):
        with tempfile.TemporaryDirectory() as temp:
            packet = Path(temp)
            files = []
            payloads = {
                "CORPUS_MANIFEST.json": b"corpus-metadata",
                "MACHINE_EVIDENCE.json": b"observer-index-metadata",
                "EXECUTION_PLAN.json": b"execution-plan-metadata",
                "source/audio/train.pcm": b"train-pcm",
                "source/audio/train.wav": b"train-wav",
                # Reserved files are intentionally absent from disk.
                "source/audio/calibration.pcm": b"calibration-pcm",
                "source/audio/locked.pcm": b"locked-pcm",
            }
            for name, raw in payloads.items():
                if "calibration" not in name and "locked" not in name:
                    target = packet / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(raw)
                files.append({"path": name, "bytes": len(raw), "sha256": v7.sha(raw)})
            (packet / "FILES.json").write_bytes(v7.canonical({
                "schema": "english-kws-dual-track-v7-files-v1", "files": files
            }) + b"\n")
            corpus = {"rows": [
                {"id": "train", "role": "train", "generation_status": "success",
                 "pcm_path": "source/audio/train.pcm", "wav_path": "source/audio/train.wav"},
                {"id": "locked", "role": "locked-test", "generation_status": "success",
                 "pcm_path": "source/audio/locked.pcm", "wav_path": "source/audio/locked.wav"},
            ]}
            evidence = {"rows": [
                {"id": "train", "observations": [], "phone_observation": None},
                {"id": "locked", "observations": [{"capture_path": "evidence/locked.json"}],
                 "phone_observation": None},
            ]}
            result = v7cli.verify_packet_inventory(packet, corpus, evidence)
            self.assertEqual(result["file_count"], len(files))
            self.assertEqual(result["opened_roles"], ["train", "development"])
            self.assertFalse(result["calibration_files_opened"])
            self.assertFalse(result["locked_test_files_opened"])
            self.assertFalse((packet / "source/audio/locked.pcm").exists())
            self.assertFalse((packet / "evidence/locked.json").exists())
            (packet / "source/audio/train.pcm").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "MEMBER_SHA256_MISMATCH"):
                v7cli.verify_packet_inventory(packet, corpus, evidence)

    def test_training_or_promotion_cannot_be_enabled_by_plan(self):
        self.plan["training_allowed"] = True
        with self.assertRaisesRegex(ValueError, "G2_CANNOT_AUTHORIZE_TRAINING_OR_PROMOTION"):
            v7.validate_plan(self.plan, PROFILE)


if __name__ == "__main__":
    unittest.main()
