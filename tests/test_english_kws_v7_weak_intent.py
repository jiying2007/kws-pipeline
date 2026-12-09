"""Small contract/math/native fixtures; none are trained-model or source evidence."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research/english_kws_v7")]
from research.english_kws_v7.weak_intent import protocol as p
from research.english_kws_v7.weak_intent import train, replay
import v7_device_binding_scored as strong_binding


def write_json(path, value):
    p.write_once(path, value)
    return {"path": path.name, "sha256": p.file_sha(path)}


def design_fixture(root):
    old = write_json(root / "old.json", {"ancestor_ids": ["vctk-speaker:p999"]})
    exclusions = write_json(root / "excluded.json", {
        "schema": "kws-weak-intent-excluded-ancestors-v1", "ancestor_ids": ["vctk-speaker:p999"],
        "input_manifests": [old]})
    mapping = {"p" + str(300 + i): i for i in range(12)}
    mapping_ref = write_json(root / "map.json", mapping)
    runtimes = []
    for family in ("fixture-family-a", "fixture-family-b"):
        files = {}
        for name in ("acoustic_model", "vocoder_model", "runner"):
            file = root / (family + "-" + name)
            file.write_bytes((family + name).encode())
            files[name] = {"path": file.name, "sha256": p.file_sha(file)}
        runtimes.append({"engine_family": family, **files, "assets": []})
    sources, rows = [], []
    for i in range(12):
        role = "train" if i % 6 < 4 else "holdout"
        family = runtimes[i // 6]["engine_family"]
        source = {"source_id": "source-%d" % i, "role": role, "engine_family": family,
                  "ancestor_ids": ["vctk-speaker:p%d" % (300 + i)], "speaker_key": "p%d" % (300 + i),
                  "native_sid": i, "speaker_map": mapping_ref}
        sources.append(source)
        for condition in p.CONDITIONS:
            row = {"row_id": "row-%d-%s" % (i, condition), "source_id": source["source_id"],
                   "condition_id": condition, "generation_intent": "fixture " + condition,
                   "native_input_ids": [1, 2, 3], "seed": 1}
            if condition == "PARTIAL":
                row["partial_family"] = "MERO" if i % 2 == 0 else "VOSEN"
            rows.append(row)
    return {"schema": "kws-weak-intent-design-v1", "study_id": "analytic-fixture-only",
            "source_exclusions": exclusions, "generation_output_directory": "not-generated",
            "sources": sources, "runtimes": runtimes, "rows": rows}


def native_generation_fixture(root, wrong_ids=False, wrong_pcm=False):
    """Analytic contract files only; no generator/model is executed here."""
    import numpy as np
    import scipy
    runtime = {"engine_family": "analytic-contract-fixture", "assets": []}
    for name in ("acoustic_model", "vocoder_model", "runner", "conversion"):
        file = root / name
        file.write_bytes(("not-a-model:" + name).encode())
        ref = {"path": file.name, "sha256": p.file_sha(file)}
        if name == "conversion":
            runtime["assets"].append(ref)
        else:
            runtime[name] = ref
    source = {"source_id": "fixture-source", "ancestor_ids": ["vctk-speaker:p900"],
              "speaker_key": "p900", "native_sid": 0, "engine_family": runtime["engine_family"], "role": "train",
              "speaker_map": write_json(root / "speaker_map.json", {"p900": 0})}
    planned = {"row_id": "fixture-row", "source_id": "fixture-source", "condition_id": "MERO",
               "generation_intent": "analytic contract only", "native_input_ids": [1, 2, 3], "seed": 1}
    request = {"request_id": planned["row_id"], "source_id": source["source_id"], "ancestor_ids": source["ancestor_ids"],
               "role": "train", "condition_id": "MERO", "intent": planned["generation_intent"], "seed": 1,
               "protocol_sha256": "a" * 64, "ancestry_audit_sha256": "b" * 64,
               "native": {"native_input_ids": [1, 2, 3], "native_sid": 0,
                          "input_shape": [1, 3], "input_dtype": "int64",
                          "speakers_sha256": source["speaker_map"]["sha256"],
                          "engine_family": runtime["engine_family"], "source_parent": "vctk-speaker:p900"},
               "source_assets": {k: v for k, v in runtime.items() if k != "engine_family"}}
    req = write_json(root / "request.json", request)
    start = write_json(root / "started.json", {"schema": "kws-native-tts-started-v1",
                       "request_sha256": req["sha256"], "logical_tts_attempt": 1, "retry_allowed": False})

    def save_array(name, array):
        with (root / name).open("xb") as stream:
            np.save(stream, array, allow_pickle=False)
        return {"file": name, "sha256": p.file_sha(root / name), "shape": list(array.shape), "dtype": str(array.dtype)}

    ids = np.array([[1, 9 if wrong_ids else 2, 3]], dtype="int64")
    sid = np.array([0], dtype="int64")
    acoustic = np.arange(640, dtype="float32").reshape(1, 8, 80)
    mel = acoustic.transpose(0, 2, 1)
    wave_float = np.zeros(6400, dtype="float32")
    feeds = {"acoustic": {"input_ids": save_array("input_ids.npy", ids), "speaker_id": save_array("speaker_id.npy", sid)},
             "vocoder": {"mel": save_array("mel.npy", mel)}}
    stages = {}
    for ordinal, (name, array) in enumerate((("acoustic", acoustic), ("vocoder", wave_float)), 1):
        component = write_json(root / (name + "-started.json"), {"component": name, "ordinal": ordinal,
                               "request_sha256": req["sha256"], "actual_inputs": feeds[name]})
        file = save_array(name + ".npy", array)
        meta = {"request_sha256": req["sha256"], "component_started_sha256": component["sha256"],
                "model_sha256": runtime[name + "_model"]["sha256"], "runner_sha256": runtime["runner"]["sha256"],
                "actual_input_files": feeds[name], "native_input_ids": [1, 2, 3], "native_sid": 0}
        if name == "vocoder":
            meta.update(acoustic_tensor_sha256=p.digest(acoustic.tobytes()),
                        input_mel_tensor_sha256=p.digest(mel.tobytes()), mel_transform={"kind": "transpose", "axes": [0, 2, 1]})
        stage = {"file": file["file"], "file_sha256": file["sha256"], "shape": file["shape"], "dtype": file["dtype"],
                 "tensor_bytes": array.nbytes, "tensor_sha256": p.digest(array.tobytes()), "native_metadata": meta}
        stages[name] = write_json(root / (name + "-first-return.json"), stage)
    pcm = (b"\x01\x00" + bytes(12798)) if wrong_pcm else bytes(12800)
    with wave.open(str(root / "audio.wav"), "wb") as stream:
        stream.setnchannels(1); stream.setsampwidth(2); stream.setframerate(16000); stream.writeframes(pcm)
    wav = {"path": "audio.wav", "sha256": p.file_sha(root / "audio.wav")}
    details = {"acoustic_first_return_sha256": stages["acoustic"]["sha256"],
               "vocoder_first_return_sha256": stages["vocoder"]["sha256"],
               "native_sample_rate": 16000, "canonical_sample_rate": 16000, "wav_file": "audio.wav",
               "wav_sha256": wav["sha256"], "pcm_sha256": p.digest(pcm), "pcm_samples": 6400,
               "conversion": {"input_tensor_sha256": p.digest(wave_float.tobytes()), "output_wav_sha256": wav["sha256"],
                              "source_sample_rate": 16000, "target_sample_rate": 16000,
                              "program_sha256": runtime["assets"][0]["sha256"], "scipy_version": scipy.__version__}}
    returned = write_json(root / "returned.json", {"schema": "kws-native-tts-returned-v1", "state": "RETURNED",
                          "request_id": planned["row_id"], "request_sha256": req["sha256"], "started_sha256": start["sha256"],
                          "logical_tts_attempts": 1, "component_attempts": 2, "component_returns": 2,
                          "retry_count": 0, "observed_evidence_status": "UNKNOWN", "details": details})
    row = {**planned, **source, "generation": returned, "wav": wav, "pcm_sha256": p.digest(pcm), "pcm_samples": 6400}
    return row, planned, source, runtime, "a" * 64, "b" * 64


class Contracts(unittest.TestCase):
    def test_unknown_is_unlabeled_never_negative(self):
        row = {"condition_id": "VOSEN", "evidence_status": {c: "UNKNOWN" for c in p.CANDIDATES}}
        self.assertEqual(p.supervision_role(row, "MERO"), "unlabeled_speech")
        self.assertEqual(p.supervision_role(row, "VOSEN"), "weak_positive_intent")
        with self.assertRaisesRegex(ValueError, "NO_SUPERVISED_OR_BLANK"):
            train.supervised_loss(None, "unlabeled_speech", None)
        row["evidence_status"]["MERO"] = "SUPPORTED_NON_TARGET"
        with self.assertRaises(ValueError):
            p.supervision_role(row, "MERO")

    def test_complete_design_rejects_cross_role_voice_and_missing_native_map(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            design = design_fixture(root)
            p.validate_design(design, root)
            bad = copy.deepcopy(design)
            bad["sources"][4]["ancestor_ids"] = bad["sources"][0]["ancestor_ids"]
            with self.assertRaisesRegex(ValueError, "ANCESTRY_REUSE"):
                p.validate_design(bad, root)
            bad = copy.deepcopy(design)
            bad["sources"][0]["native_sid"] = 99
            with self.assertRaisesRegex(ValueError, "SPEAKER_MAP"):
                p.validate_design(bad, root)

    def test_global_budget_and_no_retry_are_not_reset_by_w1(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            protocol = {"global_ledger": str(root / "ledger"),
                        "global_budget_audit": {"historical_target_fits": 15, "historical_target_updates": 30720},
                        "global_budget_audit_sha256": "a" * 64}
            record, _, _ = p.reserve_fit(protocol, "b" * 64, "c" * 64, "MERO", root / "model")
            self.assertEqual(record["previous_global_reserved_updates"], 30720)
            with self.assertRaisesRegex(ValueError, "GLOBAL_FIT_BUDGET_EXHAUSTED"):
                p.reserve_fit(protocol, "b" * 64, "c" * 64, "VOSEN", root / "other")

    def test_strong_g5_rejects_weak_schema(self):
        with self.assertRaisesRegex(ValueError, "qualified exploration model schema"):
            strong_binding.validate_manifest({"schema": p.MODEL_SCHEMA, "candidate": "MERO"})

    def test_missing_budget_audit_is_not_zero(self):
        with self.assertRaisesRegex(ValueError, "AUDIT_REQUIRED"):
            p.validate_budget_audit({}, "/tmp", "/tmp/ledger")

    def test_failed_holdout_status_stops_before_train_audio_or_fit(self):
        corpus = {"schema": p.CORPUS_SCHEMA, "protocol_sha256": "a" * 64,
                  "rows": [{"row_id": "train", "outcome": "returned"}, {"row_id": "held", "outcome": "failed"}]}
        with patch.object(p, "validate_protocol", return_value=({}, {"train": {}, "held": {}})), \
             patch.object(p, "validate_generation", side_effect=AssertionError("audio must not be opened")):
            with self.assertRaisesRegex(ValueError, "COMPLETE_RETURNED_144_COHORT"):
                p.validate_corpus(corpus, {}, "a" * 64, "/tmp", "train")

    def test_model_candidate_metadata_cannot_disagree_with_native_id(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ref = write_json(root / "MODEL_MANIFEST.json", {
                "schema": p.MODEL_SCHEMA, "candidate": "MERO", "arm": p.ARM,
                "source_qualification_id": None, "synthetic_research_qualified": False,
                "human_gold": False, "promotion_allowed": False, "speech_evidence_status": "UNKNOWN",
                "keyword_id": 1, "candidate_id": "weak-hey-mero-w1", "seed": p.SEEDS["MERO"], "pack_bytes": 216960})
            with self.assertRaisesRegex(ValueError, "CANDIDATE_IDENTITY_MISMATCH"):
                replay.validate_model(root, ref["sha256"], "a" * 64, "b" * 64)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"), "math runtime required")
class Mathematics(unittest.TestCase):
    def test_procedural_holdout_seeds_do_not_reuse_training_draws(self):
        import numpy as np
        p.validate_procedural_seeds(p.SPEC)
        bad = copy.deepcopy(p.SPEC)
        bad["procedural_nonspeech"]["holdout_seed_base"] = 7502000
        with self.assertRaisesRegex(ValueError, "PROCEDURAL_SEED_REUSE"):
            p.validate_procedural_seeds(bad)
        old = {p.digest(p.procedural_pcm(seed, np)) for seed in range(7502000, 7502012) if seed % 3 != 2}
        fresh = {p.digest(p.procedural_pcm(seed, np)) for seed in range(7600000, 7600012) if seed % 3 != 2}
        self.assertEqual(len(fresh), 8)
        self.assertTrue(fresh.isdisjoint(old))
        # Silence is intentionally the same deterministic control across seeds.
        self.assertEqual(p.procedural_pcm(7600001, np), p.procedural_pcm(7600004, np))

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "native PCM conversion verifier requires scipy")
    def test_original_native_tensors_and_pcm_are_recomputed(self):
        for bad_ids, bad_pcm, message in ((False, False, None), (True, False, "NATIVE_ID_OR_SPEAKER"),
                                          (False, True, "PCM_NOT_REPRODUCIBLE")):
            with self.subTest(bad_ids=bad_ids, bad_pcm=bad_pcm), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                args = native_generation_fixture(root, bad_ids, bad_pcm)
                if message:
                    with self.assertRaisesRegex(ValueError, message):
                        p.validate_generation(root, *args)
                else:
                    p.validate_generation(root, *args)

    def test_unlabeled_consistency_has_no_blank_or_ctc_calls(self):
        import torch
        a = torch.tensor([[[.4, -.2, .1, .0], [.2, .7, -.1, .0]]], requires_grad=True)
        b = torch.tensor([[[.1, .5, .0, -.3], [.4, .3, .0, .1]]], requires_grad=True)
        with patch.object(train.acoustic, "positive_sequence_loss", side_effect=AssertionError("unlabeled label leak")):
            loss = train.consistency_loss(a, b, torch)
            self.assertGreater(float(loss.detach()), 0)
            loss.backward()
            self.assertTrue(torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all())
            self.assertEqual(float(train.consistency_loss(a, a, torch).detach()), 0.0)

    def test_native_scored_harness_on_analytic_zero_pack(self):
        """One non-speech fixture forward, zero optimizer updates, no TTS call."""
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pack = root / "analytic-zero-pack.kwv7"
            values = np.zeros(54236, dtype="<f4")
            values[43876:43876 + 10280] = train.acoustic.make_mel_bank(np).reshape(-1)
            values[-40:] = 1.0
            pack.write_bytes(struct.pack("<8sII", b"KWSV7C01", 1, 54236) + values.tobytes())
            pcm = root / "analytic-silence.pcm"
            pcm.write_bytes(bytes(12800))
            runner = root / "runner"
            replay.compile_runner(runner)
            files = replay.run_native(runner, pack, pcm, "MERO", p.POINT, root / "replay")
            logits, result = replay.read_native(*files[:3], 6400, "MERO", p.POINT, np)
            self.assertEqual(logits.shape, (37, 4))
            self.assertTrue(np.array_equal(logits, np.zeros((37, 4))))
            self.assertTrue(result["python_c11_decoder_parity"])
            # A valid run really produced complete frame and callback artifacts.
            self.assertGreaterEqual(result["score_frames"], 1)
            self.assertTrue(all(x >= 512 for x in result["event_samples"]))


if __name__ == "__main__":
    unittest.main()
