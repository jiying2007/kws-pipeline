"""One-shot independent V7 FSMN-CTC training for the two candidate-relative manifests.

This is synthetic research training only. It reads TRAIN PCM and DEVELOPMENT
PCM for integrity at startup; DEVELOPMENT model forwards use frozen weights.
It never opens CALIBRATION or LOCKED-TEST
audio, never retries, and never promotes a product model.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import time
import wave

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"
import sys
sys.path.insert(0, str(TRAINING))
sys.path.insert(0, str(ROOT / "automation"))
import english_kws_dual_track_v7_silver as admission
import english_kws_v7_final_ipa as ipa

PLAN_PATH = ROOT / "configs/research/english-kws-dual-track-v7-training-plan.json"
REPO = "jiying2007/kws-data"
MAGIC = b"KWSV7C01"
FLOAT_COUNT = 54236
PARAMETERS = 43876
GAIN_LEVELS = (0.75, 1.0, 1.25)
UPSTREAM_TTS_SOURCE_SHA256 = "41aa6c776c7744866da4f4ef81b0e14fecc31386a851509ef52e6658f12ac589"
RUNTIME_VARIANTS = {
    "upstream-random-device": {"patch_sha256": None, "effective_tts_source_sha256": UPSTREAM_TTS_SOURCE_SHA256},
    "research-uint32-seed": {
        "patch_sha256": "b94a381228b2da32a436ef69deb645436c882e15b1976451b3e2841a69e1e6f5",
        "effective_tts_source_sha256": "ae2d87d255b87162656252006171b81158be943ca8c1b657255bdca94cfafa5f",
    },
    "research-uint32-seed-native-token-plan": {
        "upstream_tts_source_sha256": "97c140d97dfa0a34c232f02eca9340d3840dbad27288b77d81ff2e115b02409f",
        "patch_sha256": "b94a381228b2da32a436ef69deb645436c882e15b1976451b3e2841a69e1e6f5",
        "native_acquisition_patch_sha256": "df90c07f8ee6c59bf82c628ea1c2185f1672f5f9ef16e1121ed31d123da6ef5b",
        "token_plan_patch_sha256": "96a4345b810c128f89717b09593056758446341b9e77955e7f17da8f1877f059",
        "effective_tts_source_sha256": "8df46930f18b8af312aa7a01f6efacfb0348db8f8a178287757c347a17498e7e",
        "converter_wrapper_sha256": "d82e5d9614acdcb1e5d7acfb3840873b6f57e5822b8d8eaedb2dd359ab59bdae",
        "conversion_pythonhashseed": "0",
    },
}
RESEARCH_RUNTIMES = ("research-uint32-seed", "research-uint32-seed-native-token-plan")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, "DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def read_json(path):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), "REGULAR_JSON_INPUT")
    return json.loads(path.read_bytes(), object_pairs_hook=unique_pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")))


def write_once(path, value):
    raw = canonical(value) + b"\n"
    with Path(path).open("xb") as handle:
        handle.write(raw)
        handle.flush()
    return {"bytes": len(raw), "sha256": sha(raw)}


def is_digest(value):
    return isinstance(value, str) and admission.HEX64.fullmatch(value) is not None and value != "0" * 64


def load_plan(path=None):
    plan = read_json(PLAN_PATH if path is None else path)
    return validate_training_plan(plan)


def validate_training_plan(plan):
    ready = plan.get("enabled") is True
    need(plan.get("schema") == "english-kws-dual-track-v7-independent-training-plan-v1"
         and type(plan.get("enabled")) is bool
         and plan.get("source_repository") == REPO
         and re.fullmatch(r"[0-9a-f]{40}", str(plan.get("next_main_before"))) is not None,
         "VOXCPM_G3_PLAN_IDENTITY")
    if ready:
        need(plan.get("status") == "READY_FOR_MULTISOURCE_G3" and is_digest(plan.get("source_plan_sha256")),
             "G3_POSITIVE_SOURCE_PLAN_BINDING")
        release = plan.get("research_release")
        ipa.pins(release.get("final_ipa") if isinstance(release, dict) else None)
        need(isinstance(release, dict) and release.get("runtime_mode") in RESEARCH_RUNTIMES
             and is_digest(release.get("tts_binary_sha256")) and is_digest(release.get("confirmation_receipt_sha256"))
             and is_digest(release.get("packet_files_sha256")) and isinstance(release.get("snapshots"), dict)
             and bool(release["snapshots"]) and set(release["snapshots"]) <= set(admission.CANDIDATES)
             and all(is_digest(value) for value in release["snapshots"].values())
             and len(set(release["snapshots"].values())) == len(release["snapshots"]),
             "G3_CONFIRMED_PACKET_AND_CANDIDATE_SNAPSHOT_PINS")
    else:
        need(plan.get("status") == "WAITING_FOR_VOXCPM_G3_SOURCE"
             and plan.get("source_plan_sha256") == "0" * 64 and "research_release" not in plan,
             "EXACT_DISABLED_VOXCPM_G3_PLAN")
    bundle = plan.get("source_bundle")
    need(isinstance(bundle, dict)
         and bundle.get("status") == ("BOUND" if ready else "NOT_BOUND")
         and bundle.get("required_source_schema") == "english-kws-dual-track-v7-voice-clone-corpus-v1"
         and bundle.get("required_source_rows") == 96
         and bundle.get("required_source_groups") == {"train": 6, "development": 2}
         and bundle.get("required_observers") == ["qwen", "whisper", "parakeet", "phoneme"]
         and bundle.get("generator") == {
              "repository": "bluryar/VoxCPM.cpp",
              "commit": "e5b89534e379c79b923c9969b79c3858d140bedb",
              "license": "Apache-2.0",
          }
          and bundle.get("converter") == bundle["generator"]
          and bundle.get("model_python") == {
              "audio_vae_sha256": "cabe57717c94437ace644b8da7fa4db811a5bdacb437e341a875f890bf8308f9",
              "repository": "OpenBMB/VoxCPM",
              "commit": "300e4260b509066151d623dc9c0aa922cf82232b",
              "license": "Apache-2.0",
          }
          and bundle.get("model") == {
              "repository": "openbmb/VoxCPM1.5",
              "license": "Apache-2.0",
              "quantization": "Q8_0+AudioVAE-F16",
              "revision": "09c7a389438c27100dfa4e6cda1f8f0dd0d2fbfa",
              "files": {
                  "model.safetensors": "7e97ee2cd2ca891662f7da368921df08368a616410afe67461253e4dcd3823cc",
                  "audiovae.pth": "8160987a7f10acd4c49b72a9a3e974c0b5c1c786538cd4bcaac5f2df388c0f14",
              },
              "audio_vae_sample_rate": 44100,
          }
          and bundle.get("required_source_cells") == [
              "vosen-slow", "vosen-normal", "vosen-fast",
              "mero-slow", "mero-normal", "mero-fast",
              "bosen-s", "bosen-z", "memo", "nero", "hello", "morning",
          ]
          and (bundle.get("donor_reference") == release["final_ipa"]["source_lineage_sha256"]
               if ready else bundle.get("donor_reference") is None)
         and bundle.get("required_candidate_isolation") is True
         and bundle.get("no_legacy_audio_or_labels") is True
         and bundle.get("calibration_locked_reference_bytes_opened") is False
         and bundle.get("human_gold") is False
         and bundle.get("independent_human_speaker_identity_claimed") is False
         and bundle.get("training_allowed") is False
         and bundle.get("promotion_allowed") is False,
         "VOXCPM_G3_SOURCE_REQUIRED_BUT_NOT_BOUND")
    if ready:
        need(bundle.get("source_plan_sha256") == plan["source_plan_sha256"]
             and isinstance(bundle.get("source_run"), dict)
             and bundle.get("runtime_mode") == release["runtime_mode"]
             and bundle.get("model_gguf_sha256") == release["final_ipa"]["model_gguf_sha256"]
             and bundle.get("tts_binary_sha256") == release["tts_binary_sha256"], "G3_BOUND_SOURCE_RUN")
    model = plan["model"]
    need(model == {
        "family": "causal-fsmn-ctc-v1", "parameters": PARAMETERS,
        "frontend": "PCM16 mono 16 kHz -> FFT512 Hann400 hop160 center=false -> 40 HTK log1p Mel",
        "normalization": "per-bin mean/std computed only from eligible TRAIN PCM",
        "hidden": 96, "blocks": 4, "left_memory": 4, "outputs": 4,
        "ctc_target_token_ids": [1, 2, 3], "dropout_train_only": 0.1
    }, "FROZEN_43K_CAUSAL_FSMN_CTC_ARCHITECTURE")
    optimizer = plan["optimizer"]
    need(optimizer["name"] == "AdamW" and optimizer["learning_rate"] == 0.00012
         and optimizer["weight_decay"] == 0.001 and optimizer["max_grad_norm"] == 5.0
         and optimizer["updates_per_candidate"] == 192
         and optimizer["training_forwards_per_candidate"] == 384
         and optimizer["gain_levels_train_only"] == list(GAIN_LEVELS)
         and optimizer["weak_row_weight"] == 0.0
         and optimizer["group_schedule"] ==
             "round-robin six TRAIN source groups; cycle each candidate's admitted rows deterministically",
         "FIXED_SINGLE_RUN_TRAINING_BUDGET")
    need(plan["source_roles"] == {"train": 6, "development": 2},
         "EXACT_FORMAL_TRAIN_DEV_ROLE_INVENTORY")
    need(plan["evaluation"]["development_forwards_max_per_candidate"] == 24,
         "FIXED_SINGLE_PASS_DEVELOPMENT_BUDGET")
    need(plan["admission"] == {
        "minimum_train_groups": 6, "minimum_dev_groups": 2,
        "minimum_positive_rows_per_train_group": 2,
        "minimum_negative_rows_per_train_group": 4,
        "minimum_positive_rows_per_dev_group": 2,
        "minimum_negative_rows_per_dev_group": 4,
        "protocol_sha256": ipa.REGISTRY_SHA256, "train_only_full_acoustic_support": True, "unknown_is_background": False,
        "no_old_audio_or_legacy_labels": True,
        "candidate_mapping": {
            "VOSEN": "observed class 1 positive; classes 0 and 2 are negatives",
            "MERO": "observed class 2 positive; classes 0 and 1 are negatives",
        },
    }, "CANDIDATE_RELATIVE_CROSS_TRIGGER_ADMISSION")
    need(plan["training_input"] == {
        "schema": "english-kws-dual-track-v7-training-snapshot-v1",
        "allowed_roles": ["train", "development"],
        "role_counts": {"train": 6, "development": 2},
        "calibration_audio_available": False,
        "calibration_labels_available": False,
        "locked_test_audio_available": False,
        "locked_test_labels_available": False,
        "full_source_packet_downloaded_by_training_job": False,
        "full_admission_recomputed_by_training_job": False,
        "admission_stage_builds_candidate_specific_snapshots": True,
    }, "TRAIN_DEV_SNAPSHOT_ONLY_INPUT_BOUNDARY")
    need(plan["independence"]["model_parameters_shared"] is False
         and plan["independence"]["optimizer_state_shared"] is False
         and plan["independence"]["checkpoints_shared"] is False
         and plan["independence"]["training_runs_per_candidate"] == 1
         and plan["execution"]["retries"] == 0
         and plan["execution"]["run_attempt"] == 1
         and plan["execution"]["enabled"] is ready
         and plan["execution"]["automatic_expansion"] is False
         and plan["promotion_allowed"] is False,
         "INDEPENDENT_NO_RETRY_NO_PROMOTION")
    need(set(plan["candidates"]) == {"VOSEN", "MERO"}
         and plan["candidates"]["VOSEN"]["seed"] != plan["candidates"]["MERO"]["seed"]
         and plan["candidates"]["VOSEN"]["token_ids"] == [1, 2, 3]
         and plan["candidates"]["MERO"]["token_ids"] == [1, 2, 3],
         "TWO_SEPARATE_CANDIDATE_IDENTITIES_AND_SEEDS")
    pack = plan["pack"]
    need(pack == {"magic": "KWSV7C01", "version": 1, "float_count": FLOAT_COUNT,
                  "header_bytes": 16, "total_bytes": 216960,
                  "little_endian_float32": True, "candidate_id_in_header": False},
         "EXACT_KWSV7C01_PACK_GEOMETRY")
    return plan

def verify_source_bundle_contract(bundle, corpus, plan):
    """Reject any G3 corpus that drifts from the pinned VoxCPM 96-row 6/2 contract."""
    expected = plan["source_bundle"]
    need(isinstance(bundle, dict) and bundle.get("status") == "BOUND",
         "VOXCPM_SOURCE_BUNDLE_MUST_BE_BOUND")
    for key in ("required_source_schema", "required_source_rows", "required_source_groups",
                "required_observers", "required_source_cells", "generator", "converter", "model_python",
                "model", "required_candidate_isolation",
                "no_legacy_audio_or_labels", "calibration_locked_reference_bytes_opened",
                "human_gold", "independent_human_speaker_identity_claimed",
                "training_allowed", "promotion_allowed"):
        need(bundle.get(key) == expected.get(key), "VOXCPM_BUNDLE_PIN_MISMATCH:" + key)
    need(bundle.get("required_source_schema") == "english-kws-dual-track-v7-voice-clone-corpus-v1"
         and bundle.get("required_source_rows") == 96
         and bundle.get("required_source_groups") == {"train": 6, "development": 2}
         and bundle.get("required_observers") == ["qwen", "whisper", "parakeet", "phoneme"],
         "VOXCPM_EXACT_SOURCE_SCHEMA_DENOMINATOR_AND_OBSERVERS")
    need(bundle.get("required_candidate_isolation") is True
         and bundle.get("no_legacy_audio_or_labels") is True
         and bundle.get("calibration_locked_reference_bytes_opened") is False
         and bundle.get("human_gold") is False
         and bundle.get("independent_human_speaker_identity_claimed") is False
         and bundle.get("training_allowed") is False
         and bundle.get("promotion_allowed") is False,
         "VOXCPM_SYNTHETIC_ONLY_NO_TRAINING_NO_PROMOTION")
    need(isinstance(corpus, dict)
         and corpus.get("schema") == bundle["required_source_schema"]
         and corpus.get("training_allowed") is False
         and corpus.get("human_gold") is False
         and corpus.get("independent_human_speaker_identity_claimed") is False
         and corpus.get("calibration_locked_reference_bytes_opened") is False
         and corpus.get("candidate_ids") == ["hey-vosen-v7", "hey-mero-v7"]
         and corpus.get("observers") == bundle["required_observers"]
         and corpus.get("generator") == bundle["generator"]
         and corpus.get("converter") == bundle["converter"]
         and corpus.get("model_python") == bundle["model_python"]
         and corpus.get("model") == bundle["model"]
         and corpus.get("donor_reference") == bundle["donor_reference"],
         "VOXCPM_CORPUS_PROVENANCE_IDENTITY")
    source_plan_sha = corpus.get("source_plan_sha256")
    need(is_digest(source_plan_sha)
         and bundle.get("source_plan_sha256") == source_plan_sha,
         "VOXCPM_SOURCE_PLAN_SHA256_BINDING")
    run = corpus.get("run")
    need(isinstance(run, dict) and run == bundle.get("source_run")
         and run.get("repository") == REPO
         and str(run.get("run_id", "")).isdigit()
         and re.fullmatch(r"[0-9a-f]{40}", str(run.get("commit", ""))) is not None
         and re.fullmatch(r"[0-9a-f]{40}", str(run.get("parent", ""))) is not None
         and run.get("attempt") == 1,
         "VOXCPM_SOURCE_RUN_IDENTITY")
    groups = corpus.get("source_groups")
    rows = corpus.get("rows")
    need(isinstance(groups, list) and len(groups) == 8
         and isinstance(rows, list) and len(rows) == 96,
         "VOXCPM_EXACT_EIGHT_GROUP_96_ROW_DENOMINATOR")
    group_ids = [group.get("source_group_id") for group in groups]
    speaker_ids = [group.get("source_speaker_id") for group in groups]
    need(len(set(group_ids)) == len(group_ids) and len(set(speaker_ids)) == len(speaker_ids),
         "VOXCPM_UNIQUE_SOURCE_GROUP_AND_SPEAKER_IDENTITIES")
    need(Counter(group.get("role") for group in groups)
         == Counter({"train": 6, "development": 2})
         and all(group.get("role") in ("train", "development") for group in groups),
         "VOXCPM_EXACT_TRAIN_DEV_GROUP_SPLIT")
    ipa.verify_formal_lineage(groups, bundle.get("donor_reference"))
    group_by_id = {group["source_group_id"]: group for group in groups}
    expected_cells = bundle["required_source_cells"]
    need(len(expected_cells) == 12 and len(set(expected_cells)) == 12,
         "VOXCPM_TWELVE_FIXED_SOURCE_CELLS")
    seen_ids, seen_pairs, seen_pcm, seen_wav = set(), set(), set(), set()
    base_owners = {}
    for row in rows:
        row_id = row.get("id")
        group = group_by_id.get(row.get("source_group_id"))
        need(isinstance(row_id, str) and row_id not in seen_ids and group is not None
             and row.get("source_speaker_id") == group["source_speaker_id"]
             and row.get("role") == group["role"]
             and row.get("cell_id") in expected_cells,
             "VOXCPM_ROW_SOURCE_AND_CELL_IDENTITY")
        pair = (row["source_group_id"], row["cell_id"])
        need(pair not in seen_pairs, "VOXCPM_DUPLICATE_GROUP_CELL")
        seen_ids.add(row_id)
        seen_pairs.add(pair)
        need(row.get("human_gold") is False and row.get("training_allowed") is False,
             "VOXCPM_ROW_SYNTHETIC_FLAGS")
        if row.get("generation_status") != "success":
            need(all(row.get(key) is None for key in ("pcm_sha256", "wav_sha256", "pcm_samples")),
                 "FAILED_ROW_HAS_USABLE_AUDIO")
            continue
        base = row.get("base_wav_sha256")
        owner = (row["source_group_id"], row["cell_id"].split("-")[0] if row["cell_id"].startswith(("mero-", "vosen-")) else row["cell_id"])
        need(is_digest(base) and base_owners.setdefault(base, owner) == owner,
             "VOXCPM_RAW_GENERATION_IDENTITY_AND_GROUP_ISOLATION")
        for key, seen in (("pcm_sha256", seen_pcm), ("wav_sha256", seen_wav)):
            value = row.get(key)
            need(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                 and value not in seen, "VOXCPM_UNIQUE_AUDIO_HASH:" + key)
            seen.add(value)
        need(type(row.get("pcm_samples")) is int and row["pcm_samples"] > 0
             and row.get("sample_rate") == 16000 and row.get("channels") == 1
             and row.get("human_gold") is False and row.get("training_allowed") is False,
             "VOXCPM_ROW_AUDIO_AND_SYNTHETIC_FLAGS")
        admission.safe_relative(row.get("pcm_path"))
        admission.safe_relative(row.get("wav_path"))
    need(len(seen_pairs) == 96
         and all(sum(row["source_group_id"] == group_id for row in rows) == 12
                 for group_id in group_ids),
         "VOXCPM_EACH_GROUP_HAS_EXACTLY_TWELVE_CELLS")
    return {
        "status": "PASS_VOXCPM_G3_SOURCE_CONTRACT",
        "source_rows": len(rows),
        "source_groups": len(groups),
        "role_counts": {"train": 6, "development": 2},
        "candidate_ids": list(corpus["candidate_ids"]),
        "source_plan_sha256": source_plan_sha,
        "source_run": run,
        "calibration_or_locked_test_opened": False,
        "training_authorized": False,
        "optimizer_updates": 0,
        "product_promotion_allowed": False,
    }


def guard(plan, env=None, event=None):
    need(plan.get("enabled") is True
         and plan.get("status") == "READY_FOR_MULTISOURCE_G3"
         and re.fullmatch(r"[0-9a-f]{64}", plan.get("source_plan_sha256", "")) is not None,
         "G3_MULTISOURCE_BUNDLE_NOT_READY")
    env = os.environ if env is None else env
    required = {
        "GITHUB_ACTIONS": "true", "GITHUB_REPOSITORY": REPO,
        "GITHUB_EVENT_NAME": "push", "GITHUB_REF": "refs/heads/main",
        "GITHUB_RUN_ATTEMPT": "1",
    }
    need(all(env.get(key) == value for key, value in required.items()),
         "PUBLIC_MAIN_FIRST_ATTEMPT_TRAINING_ONLY")
    head = env.get("GITHUB_SHA", "")
    run_id = env.get("GITHUB_RUN_ID", "")
    need(re.fullmatch(r"[0-9a-f]{40}", head) is not None
         and re.fullmatch(r"[1-9][0-9]*", run_id) is not None,
         "VALID_GITHUB_MAIN_RUN_ID")
    if event is None:
        event = read_json(env["GITHUB_EVENT_PATH"])
    need(event.get("before") == plan["next_main_before"]
         and event.get("after") == head
         and event.get("ref") == "refs/heads/main"
         and event.get("forced") is False and event.get("deleted") is False
         and event.get("repository", {}).get("full_name") == REPO
         and event.get("repository", {}).get("private") is False,
         "EXACT_FIRST_MAIN_SUCCESSOR_AND_PUBLIC_REPOSITORY")
    return {
        "repository": REPO, "run_id": int(run_id), "commit": head,
        "parent": plan["next_main_before"], "attempt": 1,
        "source_bundle_sha256": plan["source_plan_sha256"],
    }

def read_pcm(row, snapshot):
    raw = admission.read_member(snapshot, row["pcm_path"], row["pcm_sha256"], limit=1024 * 1024)
    wav = admission.read_member(snapshot, row["wav_path"], row["wav_sha256"], limit=4 * 1024 * 1024)
    with wave.open(io.BytesIO(wav), "rb") as stream:
        need((stream.getnchannels(), stream.getsampwidth(), stream.getframerate(),
              stream.getcomptype(), stream.getnframes())
             == (1, 2, 16000, "NONE", row["pcm_samples"]), "ORIGINAL_PCM16_WAV_GEOMETRY")
        decoded = stream.readframes(stream.getnframes())
    need(decoded == raw and sha(decoded) == row["pcm_sha256"], "ORIGINAL_PCM_WAV_IDENTITY")
    admission.verify_sample_count(row["pcm_samples"])
    return raw


def verify_training_snapshot(snapshot, candidate, plan):
    """Verify only candidate-specific TRAIN+DEV bytes; no full G2 packet is available here."""
    snapshot = Path(snapshot)
    need(snapshot.is_dir() and not snapshot.is_symlink(), "REGULAR_TRAIN_DEV_SNAPSHOT_DIRECTORY")
    snapshot_meta = read_json(snapshot / "SNAPSHOT.json")
    snapshot_raw = (snapshot / "SNAPSHOT.json").read_bytes()
    manifest = read_json(snapshot / "MANIFEST.json")
    manifest_raw = (snapshot / "MANIFEST.json").read_bytes()
    files = read_json(snapshot / "FILES.json")
    files_raw = (snapshot / "FILES.json").read_bytes()
    need(sha(manifest_raw) == snapshot_meta.get("manifest_sha256"),
         "TRAIN_DEV_MANIFEST_SHA256")
    need(sha(files_raw) == snapshot_meta.get("files_manifest_sha256"),
         "TRAIN_DEV_FILES_MANIFEST_SHA256")
    need(snapshot_meta.get("schema") == "english-kws-dual-track-v7-training-snapshot-v1"
         and snapshot_meta.get("candidate") == candidate
         and manifest.get("schema") == "english-kws-dual-track-v7-training-snapshot-manifest-v1"
         and manifest.get("candidate") == candidate
         and manifest.get("training_snapshot_allowed") is True,
         "EXACT_CANDIDATE_TRAIN_DEV_SNAPSHOT")
    need(files.get("schema") == "english-kws-dual-track-v7-training-snapshot-files-v1"
         and files.get("candidate") == candidate and isinstance(files.get("files"), list),
         "TRAIN_DEV_FILES_SCHEMA")
    rows = manifest.get("rows")
    groups = manifest.get("source_groups")
    need(isinstance(rows, list) and isinstance(groups, list)
         and all(row.get("role") in ("train", "development") for row in rows),
         "NO_CALIBRATION_OR_LOCKED_ROWS_IN_TRAINING_SNAPSHOT")
    group_roles = {group.get("source_group_id"): group.get("role") for group in groups}
    role_counts = Counter(group_roles.values())
    need(role_counts == Counter({"train": 6, "development": 2})
         and len(group_roles) == 8
         and len(set(group.get("source_speaker_id") for group in groups)) == 8
         and all(role in ("train", "development") for role in group_roles.values()),
         "TRAIN_DEV_ONLY_GROUP_PARTITION")
    row_ids = set()
    expected_files = {"MANIFEST.json"}
    train_rows = []
    dev_rows = []
    for row in rows:
        row_id = admission.safe_relative(row.get("id"))
        need("/" not in row_id and "\\" not in row_id and row_id not in row_ids,
             "UNIQUE_SAFE_TRAIN_DEV_ROW_ID")
        row_ids.add(row_id)
        role = row["role"]
        need(group_roles.get(row.get("source_group_id")) == role
             and row.get("optimizer_allowed") is False
             and row.get("locked_test_sealed") is False
             and row.get("tier") == "silver"
             and row.get("research_class") in (0, 1),
             "TRAIN_DEV_ROW_PROVENANCE_AND_LABEL")
        pcm_name = admission.safe_relative(row.get("pcm_path"))
        wav_name = admission.safe_relative(row.get("wav_path"))
        need(pcm_name not in expected_files and wav_name not in expected_files,
             "UNIQUE_TRAIN_DEV_AUDIO_PATHS")
        expected_files.update((pcm_name, wav_name))
        if role == "train":
            need(row.get("training_eligible") is True
                 and row.get("training_class") == row.get("research_class")
                 and row.get("training_class") in (0, 1)
                 and isinstance(row.get("training_weight"), (int, float))
                 and type(row["training_weight"]) in (float, int) and row["training_weight"] == 1.0,
                 "TRAIN_ROW_OPTIMIZER_ELIGIBILITY")
            train_rows.append(row)
        else:
            need(row.get("training_eligible") is False
                 and row.get("training_class") is None
                 and row.get("training_weight") == 0.0,
                 "DEVELOPMENT_ROW_NEVER_OPTIMIZER_ELIGIBLE")
            dev_rows.append(row)
    eligible_dev_rows = [row for row in dev_rows
                         if row["tier"] == "silver" and row["research_class"] in (0, 1)]
    for group_id in (group_id for group_id, role in group_roles.items() if role == "development"):
        group_rows = [row for row in eligible_dev_rows if row["source_group_id"] == group_id]
        need(sum(row["research_class"] == 1 for row in group_rows) >= 2
             and sum(row["research_class"] == 0 for row in group_rows) >= 4,
             "BALANCED_DEVELOPMENT_GROUP_ROWS")
    # Reject extra calibration/locked paths before opening any listed file bytes.
    seen = set()
    for item in files["files"]:
        need(isinstance(item, dict) and set(item) == {"path", "bytes", "sha256"},
             "TRAIN_DEV_FILE_ENTRY")
        name = admission.safe_relative(item["path"])
        need(name not in seen and type(item["bytes"]) is int and item["bytes"] >= 0
             and re.fullmatch(r"[0-9a-f]{64}", str(item["sha256"])) is not None,
             "UNIQUE_SIZED_TRAIN_DEV_FILE")
        seen.add(name)
    need(seen == expected_files, "NO_EXTRA_OR_MISSING_TRAIN_DEV_FILES")
    total_bytes = 0
    for item in files["files"]:
        raw = admission.read_member(snapshot, item["path"], item["sha256"], limit=4 * 1024 * 1024)
        need(len(raw) == item["bytes"], "TRAIN_DEV_FILE_BYTE_COUNT")
        total_bytes += len(raw)
    need(snapshot_meta.get("role_counts") == {"train": 6, "development": 2}
         and snapshot_meta.get("training_rows") == len(train_rows)
         and snapshot_meta.get("development_rows") == len(eligible_dev_rows)
         and snapshot_meta.get("file_count") == len(files["files"])
         and snapshot_meta.get("verified_bytes") == total_bytes
         and re.fullmatch(r"[0-9a-f]{64}", str(snapshot_meta.get("source_candidate_manifest_sha256"))) is not None
         and re.fullmatch(r"[0-9a-f]{64}", str(snapshot_meta.get("source_packet_files_manifest_sha256"))) is not None,
         "TRAIN_DEV_SNAPSHOT_COUNTS_AND_BYTES")
    for key in ("calibration_rows_included", "locked_test_rows_included",
                "calibration_labels_included", "locked_test_labels_included",
                "calibration_audio_included", "locked_test_audio_included",
                "locked_test_access_in_training_job"):
        need(snapshot_meta.get(key) is False, "SEALED_ROLE_EXCLUDED:" + key)
    source_run = manifest.get("source_run")
    need(isinstance(source_run, dict) and source_run == snapshot_meta.get("source_run")
         and source_run.get("repository") == REPO
         and str(source_run.get("run_id", "")).isdigit()
         and re.fullmatch(r"[0-9a-f]{40}", str(source_run.get("commit", ""))) is not None
         and re.fullmatch(r"[0-9a-f]{40}", str(source_run.get("parent"))) is not None
         and source_run.get("attempt") == 1
         and manifest.get("source_plan_sha256") == plan["source_plan_sha256"]
         and snapshot_meta.get("source_plan_sha256") == plan["source_plan_sha256"],
         "TRAIN_DEV_SNAPSHOT_SOURCE_BUNDLE_IDENTITY")
    if plan.get("enabled") is True:
        release = plan["research_release"]
        need(manifest.get("final_ipa") == snapshot_meta.get("final_ipa") == release["final_ipa"]
             and source_run == plan["source_bundle"]["source_run"]
             and sha(snapshot_raw) == release["snapshots"][candidate]
             and snapshot_meta["source_packet_files_manifest_sha256"] == release["packet_files_sha256"],
             "TRAIN_DEV_REGISTERED_SOURCE_PACKET_AND_SNAPSHOT")
    candidate_plan = plan["candidates"][candidate]
    need(manifest.get("candidate_id") == candidate_plan["candidate_id"]
         and snapshot_meta.get("candidate_id") == candidate_plan["candidate_id"]
         and manifest.get("phrase") == candidate_plan["phrase"]
         and manifest.get("ipa") == candidate_plan["ipa"]
         and manifest.get("ctc_tokens") == candidate_plan["token_labels"]
         and manifest.get("ctc_token_ids") == candidate_plan["token_ids"],
         "TRAIN_DEV_CANDIDATE_PRONUNCIATION_BINDING")
    return manifest, {
        **snapshot_meta,
        "snapshot_sha256": sha(snapshot_raw),
        "manifest_sha256": sha(manifest_raw),
        "files_manifest_sha256": sha(files_raw),
    }


def make_mel_bank(np):
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)
    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    mel_points = np.linspace(hz_to_mel(0.0), hz_to_mel(8000.0), 42)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor(513 * hz_points / 16000.0).astype(int)
    bank = np.zeros((257, 40), dtype=np.float32)
    for band in range(40):
        left, center, right = bins[band:band + 3]
        center = max(center, left + 1)
        right = max(right, center + 1)
        for index in range(left, min(center, 257)):
            bank[index, band] = (index - left) / float(center - left)
        for index in range(center, min(right, 257)):
            bank[index, band] = (right - index) / float(right - center)
    return bank


def build_model(torch):
    nn = torch.nn
    functional = torch.nn.functional

    class MemoryBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(96, 96)
            self.memory = nn.Conv1d(96, 96, kernel_size=5, groups=96)
            self.dropout = nn.Dropout(p=0.1)

        def forward(self, value):
            projected = self.linear(value)
            delayed = self.memory(functional.pad(projected.transpose(1, 2), (4, 0))).transpose(1, 2)
            return self.dropout(functional.relu(value + delayed))

    class CausalFsmnCtc(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Linear(40, 96)
            self.layers = nn.ModuleList([MemoryBlock() for _ in range(4)])
            self.output = nn.Linear(96, 4)

        def forward(self, value):
            value = self.input(value)
            for layer in self.layers:
                value = layer(value)
            return self.output(value)

    model = CausalFsmnCtc()
    need(sum(parameter.numel() for parameter in model.parameters()) == PARAMETERS,
         "EXACT_43876_PARAMETER_COUNT")
    return model


def extract_features(pcm, bank, torch, np):
    waveform = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    need(waveform.size >= 6400, "35_FRAME_CTC_MODEL_INPUT_GEOMETRY")
    signal = torch.from_numpy(waveform)
    window = torch.hann_window(400, periodic=True)
    spectrum = torch.stft(signal, n_fft=512, hop_length=160, win_length=400,
                          window=window, center=False, return_complex=True)
    power = spectrum.abs().square().transpose(0, 1)
    mel = power @ torch.from_numpy(bank)
    features = torch.log1p(mel).cpu().numpy().astype(np.float32)
    need(features.ndim == 2 and features.shape[1] == 40 and features.shape[0] >= 35
         and np.isfinite(features).all(), "FINITE_40_MEL_FEATURES")
    return features


def gain_features(features, gain, np):
    power = np.maximum(np.expm1(features.astype(np.float64)), 0.0)
    return np.log1p(power * (gain * gain)).astype(np.float32)


def positive_sequence_loss(logits, torch, functional):
    log_probs = functional.log_softmax(logits, dim=-1).transpose(0, 1)
    frames = logits.shape[1]
    target = torch.tensor([1, 2, 3], dtype=torch.long)
    positive = functional.ctc_loss(
        log_probs, target, torch.tensor([frames], dtype=torch.long),
        torch.tensor([3], dtype=torch.long), blank=0, reduction="none",
        zero_infinity=False
    )[0] / float(frames)
    blank = -log_probs[:, :, 0].mean()
    return positive, blank, blank - positive


def greedy_sequence(logits, torch):
    indices = logits.argmax(dim=-1)[0].detach().cpu().tolist()
    collapsed = []
    previous = None
    for frame_index, token in enumerate(indices):
        if token != previous and token != 0:
            collapsed.append((int(token), frame_index))
        previous = token
    tokens = [item[0] for item in collapsed]
    events = []
    for index in range(max(0, len(collapsed) - 2)):
        if tokens[index:index + 3] == [1, 2, 3]:
            events.append(collapsed[index + 2][1])
    return tokens, events


def pack_model(state, bank, mean, scale, candidate_id, np):
    ordered = [
        state["input.weight"], state["input.bias"],
    ]
    for index in range(4):
        ordered.extend([
            state[f"layers.{index}.linear.weight"],
            state[f"layers.{index}.linear.bias"],
            state[f"layers.{index}.memory.weight"],
            state[f"layers.{index}.memory.bias"],
        ])
    ordered.extend([state["output.weight"], state["output.bias"]])
    arrays = []
    for tensor in ordered:
        value = tensor.detach().cpu().numpy().astype("<f4", copy=False)
        need(np.isfinite(value).all(), "FINITE_MODEL_TENSOR")
        arrays.append(value.reshape(-1))
    arrays.extend([
        np.asarray(bank, dtype="<f4").reshape(-1),
        np.asarray(mean, dtype="<f4").reshape(-1),
        np.asarray(scale, dtype="<f4").reshape(-1),
    ])
    floats = np.concatenate(arrays).astype("<f4", copy=False)
    need(floats.size == FLOAT_COUNT and np.isfinite(floats).all(),
         "EXACT_54236_FLOAT_PACK")
    need(candidate_id in (1, 2), "CANDIDATE_ID")
    return MAGIC + struct.pack("<II", 1, FLOAT_COUNT) + floats.tobytes()


def verify_confirmation(path, release):
    need(path is not None, "RESEARCH_CONFIRMATION_REQUIRED")
    receipt = read_json(path)
    need(sha(Path(path).read_bytes()) == release["confirmation_receipt_sha256"]
         and receipt.get("schema") == "kws-final-ipa-training-release-v1"
         and receipt.get("runtime_mode") == release["runtime_mode"] and release["runtime_mode"] in RESEARCH_RUNTIMES
         and receipt.get("tts_binary_sha256") == release["tts_binary_sha256"]
         and receipt.get("final_ipa") == release["final_ipa"],
         "CONFIRMED_NEW_SYNTHETIC_ONLY_BATCH_REQUIRED")
    ipa.verify_gates(receipt.get("gates"), release["final_ipa"])


class ExecutionCounts:
    """Record entered and completed calls, including a failed first attempt."""
    def __init__(self):
        self.attempted = {key:0 for key in ("train", "development", "frozen_reload_alignment", "onnx_export_trace")}
        self.completed = dict(self.attempted)
        self.updates = 0

    def enter(self, kind):
        self.attempted[kind] += 1

    def finish(self, kind):
        self.completed[kind] += 1

    def call(self, kind, model, values):
        self.enter(kind)
        result = model(values)
        self.finish(kind)
        return result

    def report(self):
        auxiliary = {key:self.completed[key] for key in ("frozen_reload_alignment", "onnx_export_trace")}
        return dict(actual_optimizer_updates=self.updates, actual_training_forwards=self.completed["train"],
                    actual_development_forwards=self.completed["development"],
                    actual_auxiliary_forwards=auxiliary, auxiliary_forward_total=sum(auxiliary.values()),
                    attempted_forwards=dict(self.attempted))


def run(snapshot, candidate, output, *, confirmation=None, plan_path=None, env=None, event=None):
    plan = load_plan(plan_path)
    need(candidate in ("VOSEN", "MERO"), "EXACT_CANDIDATE")
    identity = guard(plan, env=env, event=event)
    need(candidate in plan["research_release"]["snapshots"], "CANDIDATE_NOT_ADMITTED_FOR_THIS_RELEASE")
    verify_confirmation(confirmation, plan["research_release"])
    snapshot = Path(snapshot)
    output = Path(output)
    need(not output.exists() and output.parent.is_dir(), "NEW_ONE_SHOT_MODEL_OUTPUT")
    manifest, snapshot_info = verify_training_snapshot(snapshot, candidate, plan)
    manifest_sha = snapshot_info["source_candidate_manifest_sha256"]
    snapshot_sha = snapshot_info["snapshot_sha256"]
    candidate_plan = plan["candidates"][candidate]
    output.mkdir(mode=0o700)
    started = {
        "schema": "english-kws-dual-track-v7-training-start-v1",
        "run": identity, "candidate": candidate,
        "candidate_id": candidate_plan["candidate_id"],
        "candidate_manifest_sha256": manifest_sha,
        "training_snapshot_sha256": snapshot_sha,
        "training_plan_sha256": sha(canonical(plan)),
        "seed": candidate_plan["seed"],
        "optimizer_updates_budget": plan["optimizer"]["updates_per_candidate"],
        "training_forwards_budget": plan["optimizer"]["training_forwards_per_candidate"],
        "development_forwards_max": plan["evaluation"]["development_forwards_max_per_candidate"],
        "calibration_pcm_opened": False, "locked_test_pcm_opened": False,
        "retry": False,
    }
    write_once(output / "STARTED.json", started)
    counts = ExecutionCounts()
    try:
        train_rows = [row for row in manifest["rows"]
                      if row["role"] == "train" and row["training_eligible"] is True]
        dev_rows = [row for row in manifest["rows"]
                    if row["role"] == "development" and row["tier"] == "silver"
                    and row["research_class"] in (0, 1)]
        need(len({row["source_group_id"] for row in train_rows}) == 6
             and len({row["source_group_id"] for row in dev_rows}) == 2
             and len(dev_rows) <= plan["evaluation"]["development_forwards_max_per_candidate"]
             and all(row["role"] == "train" and row["training_class"] in (0, 1)
                     and row["optimizer_allowed"] is False for row in train_rows)
             and all(row["role"] == "development" and row["training_class"] is None
                     and row["optimizer_allowed"] is False for row in dev_rows),
             "TRAIN_AND_DEV_ROLE_ISOLATION")
        train_groups = sorted({row["source_group_id"] for row in train_rows})
        positives = {group: sorted([row for row in train_rows
                                    if row["source_group_id"] == group and row["training_class"] == 1],
                                   key=lambda row: row["id"]) for group in train_groups}
        negatives = {group: sorted([row for row in train_rows
                                    if row["source_group_id"] == group and row["training_class"] == 0],
                                   key=lambda row: row["id"]) for group in train_groups}
        need(all(len(positives[group]) >= 2 and len(negatives[group]) >= 4 for group in train_groups),
             "BALANCED_TRAIN_GROUPS")
        import numpy as np
        import torch
        import torch.nn.functional as functional
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.manual_seed(candidate_plan["seed"])
        np.random.seed(candidate_plan["seed"])
        torch.use_deterministic_algorithms(True)
        torch.backends.mkldnn.enabled = False
        bank = make_mel_bank(np)
        train_features = {}
        for row in train_rows:
            pcm = read_pcm(row, snapshot)
            train_features[row["id"]] = extract_features(pcm, bank, torch, np)
        concatenated = np.concatenate([train_features[row["id"]] for row in train_rows], axis=0)
        mean = concatenated.mean(axis=0).astype(np.float32)
        scale = np.maximum(concatenated.std(axis=0), 1e-5).astype(np.float32)
        need(np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all(),
             "TRAIN_ONLY_NORMALIZATION")
        model = build_model(torch)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=plan["optimizer"]["learning_rate"],
            weight_decay=plan["optimizer"]["weight_decay"]
        )
        trace = []
        began = time.perf_counter()
        updates = plan["optimizer"]["updates_per_candidate"]
        for step in range(updates):
            group = train_groups[step % len(train_groups)]
            position = step // len(train_groups)
            positive_row = positives[group][position % len(positives[group])]
            negative_row = negatives[group][position % len(negatives[group])]
            positive_gain = GAIN_LEVELS[(step + int(positive_row["pcm_sha256"][:2], 16)) % len(GAIN_LEVELS)]
            negative_gain = GAIN_LEVELS[(step + int(negative_row["pcm_sha256"][:2], 16) + 1) % len(GAIN_LEVELS)]
            pos_values = gain_features(train_features[positive_row["id"]], positive_gain, np)
            neg_values = gain_features(train_features[negative_row["id"]], negative_gain, np)
            pos_input = torch.from_numpy(((pos_values - mean) / scale).astype(np.float32)).unsqueeze(0)
            neg_input = torch.from_numpy(((neg_values - mean) / scale).astype(np.float32)).unsqueeze(0)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            pos_logits = counts.call("train", model, pos_input)
            neg_logits = counts.call("train", model, neg_input)
            pos_loss, pos_blank, pos_margin = positive_sequence_loss(pos_logits, torch, functional)
            neg_positive, neg_blank, neg_margin = positive_sequence_loss(neg_logits, torch, functional)
            pos_total = (pos_loss + functional.softplus(0.5 - 4.0 * pos_margin)
                         ) * float(positive_row["training_weight"])
            neg_total = (0.35 * neg_blank + functional.softplus(0.5 + 4.0 * neg_margin)
                         ) * float(negative_row["training_weight"])
            total = (pos_total + neg_total) / 2.0
            need(bool(torch.isfinite(total)), "FINITE_TRAINING_LOSS")
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            counts.updates += 1
            if step % 16 == 0 or step == updates - 1:
                trace.append({
                    "step": step + 1, "loss": float(total.detach()),
                    "positive_loss": float(pos_total.detach()),
                    "negative_loss": float(neg_total.detach()),
                    "positive_blank_loss": float(pos_blank.detach()),
                    "negative_positive_ctc_loss": float(neg_positive.detach()),
                    "negative_blank_loss": float(neg_blank.detach()),
                    "positive_group": group,
                })
        model.eval()
        model_dir = output / "models"
        model_dir.mkdir()
        pt_path = model_dir / "candidate.pt"
        torch.save(model.state_dict(), pt_path)
        reloaded = build_model(torch)
        reloaded.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True), strict=True)
        reloaded.eval()
        probe_row = positives[train_groups[0]][0]
        probe = torch.from_numpy(((train_features[probe_row["id"]] - mean) / scale).astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            original_logits = counts.call("frozen_reload_alignment", model, probe)
            reloaded_logits = counts.call("frozen_reload_alignment", reloaded, probe)
            need(torch.equal(original_logits, reloaded_logits), "FROZEN_WEIGHT_RELOAD_EXACT")
        npz_path = model_dir / "candidate.npz"
        np.savez(npz_path, mel_filters=bank, train_mean=mean, train_scale=scale,
                 **{key: value.detach().cpu().numpy() for key, value in reloaded.state_dict().items()})
        onnx_path = model_dir / "candidate.onnx"
        def count_export_forward(_module, _inputs):
            counts.enter("onnx_export_trace")
        def finish_export_forward(_module, _inputs, _output):
            counts.finish("onnx_export_trace")
        export_counter = reloaded.register_forward_pre_hook(count_export_forward)
        export_complete = reloaded.register_forward_hook(finish_export_forward)
        try:
            torch.onnx.export(
                reloaded, probe, onnx_path.as_posix(),
                input_names=["fbank40"], output_names=["frame_ctc_logits"],
                opset_version=17, dynamo=False,
                dynamic_axes={"fbank40": {1: "frames"}, "frame_ctc_logits": {1: "frames"}}
            )
        finally:
            export_counter.remove()
            export_complete.remove()
        need(onnx_path.is_file() and onnx_path.stat().st_size > 10000, "ONNX_EXPORT")
        candidate_id = candidate_plan["keyword_id"]
        pack = pack_model(reloaded.state_dict(), bank, mean, scale, candidate_id, np)
        pack_path = model_dir / "candidate.kwv7"
        with pack_path.open("xb") as handle:
            handle.write(pack)
        need(len(pack) == 216960 and pack[:8] == MAGIC
             and struct.unpack("<II", pack[8:16]) == (1, FLOAT_COUNT),
             "KWSV7C01_PACK_READBACK")
        # The DEVELOPMENT set is opened only after final weights are frozen.
        dev_results = []
        with torch.no_grad():
            for row in dev_rows:
                pcm = read_pcm(row, snapshot)
                features = extract_features(pcm, bank, torch, np)
                model_input = torch.from_numpy(((features - mean) / scale).astype(np.float32)).unsqueeze(0)
                logits = counts.call("development", reloaded, model_input)
                tokens, event_frames = greedy_sequence(logits, torch)
                dev_results.append({
                    "id": row["id"], "source_group_id": row["source_group_id"],
                    "pcm_sha256": row["pcm_sha256"], "research_class": row["research_class"],
                    "tier": row["tier"], "tokens": tokens, "event_frames": event_frames,
                    "full_sequence_event": bool(event_frames),
                })
        dev_positive = [row for row in dev_results if row["research_class"] == 1]
        dev_negative = [row for row in dev_results if row["research_class"] == 0]
        need(len(dev_positive) >= 4 and len(dev_negative) >= 8, "MINIMUM_ADMITTED_DEV_ROWS")
        dev_summary = {
            "positive_rows": len(dev_positive),
            "positive_hits": sum(row["full_sequence_event"] for row in dev_positive),
            "negative_rows": len(dev_negative),
            "negative_false_or_extra_events": sum(len(row["event_frames"]) for row in dev_negative),
            "source_groups": sorted({row["source_group_id"] for row in dev_results}),
            "single_post_freeze_pass": True,
            "threshold_tuning": False,
            "model_selection": False,
        }
        model_files = [pt_path, npz_path, onnx_path, pack_path]
        model_hashes = {path.name: {"bytes": path.stat().st_size, "sha256": sha(path.read_bytes())}
                        for path in model_files}
        need(counts.updates == 192 and counts.completed["train"] == 384
             and counts.completed["development"] == len(dev_rows) <= plan["evaluation"]["development_forwards_max_per_candidate"],
             "ACTUAL_ONE_SHOT_TRAIN_DEV_BUDGET")
        result = {
            "schema": "english-kws-dual-track-v7-training-result-v1",
            "status": "SYNTHETIC_RESEARCH_TRAINED_NOT_PRODUCT_QUALIFIED",
            "candidate": candidate, "candidate_id": candidate_plan["candidate_id"],
            "training_snapshot_sha256": snapshot_sha,
            "source_bundle_sha256": plan["source_plan_sha256"],
            "source_candidate_manifest_sha256": manifest_sha,
            "phrase": candidate_plan["phrase"], "ipa": candidate_plan["ipa"],
            "token_labels": candidate_plan["token_labels"], "token_ids": [1, 2, 3],
            "seed": candidate_plan["seed"], "model_parameters": PARAMETERS,
            "optimizer": plan["optimizer"]["name"],
            **counts.report(),
            "auxiliary_forwards_use_frozen_weights_and_train_probe": True,
            "train_rows": len(train_rows),
            "train_source_groups": len(train_groups),
            "dev_rows": len(dev_rows),
            "dev": dev_summary,
            "development_rows": dev_results,
            "train_only_normalization": True,
            "train_only_gain_augmentation": list(GAIN_LEVELS),
            "calibration_pcm_opened": False,
            "locked_test_pcm_opened": False,
            "locked_test_used_for_training_or_mining": False,
            "real_human_far_frr": "NOT_RUN",
            "physical_ssc305": "NOT_RUN",
            "product_promotion_allowed": False,
            "model_files": model_hashes,
            "training_cpu_seconds": round(time.perf_counter() - began, 3),
            "loss_trace": trace,
        }
        training = {
            "schema": "english-kws-dual-track-v7-training-ledger-v1",
            "candidate": candidate, "candidate_manifest_sha256": manifest_sha,
            "training_snapshot_sha256": snapshot_sha,
            "source_bundle_sha256": plan["source_plan_sha256"],
            "training_plan_sha256": sha(canonical(plan)),
            "seed": candidate_plan["seed"], "training_rows": len(train_rows),
            **counts.report(),
            "training_source_groups": train_groups,
            "development_gradients": False, "calibration_gradients": False,
            "locked_test_gradients": False, "model_initialization_shared": False,
            "optimizer_state_shared": False, "retry": False,
        }
        write_once(output / "TRAINING.json", training)
        write_once(output / "RESULT.json", result)
        manifest_out = {
            "schema": "english-kws-dual-track-v7-model-manifest-v1",
            "candidate": candidate, "candidate_id": candidate_plan["candidate_id"],
            "phrase": candidate_plan["phrase"], "ipa": candidate_plan["ipa"],
            "token_labels": candidate_plan["token_labels"], "token_ids": [1, 2, 3],
            "model_parameters": PARAMETERS, "pack_magic": MAGIC.decode("ascii"),
            "pack_bytes": len(pack), "pack_sha256": sha(pack),
            "candidate_manifest_sha256": manifest_sha,
            "training_plan_sha256": sha(canonical(plan)),
            "source_bundle_sha256": plan["source_plan_sha256"],
            "training_run_id": identity["run_id"], "training_commit": identity["commit"],
            "product_promotion_allowed": False,
        }
        write_once(output / "MODEL_MANIFEST.json", manifest_out)
        print(json.dumps({"status": result["status"], "candidate": candidate,
                          "optimizer_updates": updates, "dev": dev_summary,
                          "pack_sha256": sha(pack), "product_promotion_allowed": False}, sort_keys=True))
        return result
    except BaseException as exc:
        write_once(output / "STOP.json", {
            "schema": "english-kws-dual-track-v7-training-stop-v1",
            "status": "STOP_NO_RETRY",
            "candidate": candidate, "source_bundle_sha256": plan["source_plan_sha256"],
            "exception_type": type(exc).__name__,
            "reason": str(exc)[:520], "retry_allowed": False,
            **counts.report(),
            "calibration_pcm_opened": False, "locked_test_pcm_opened": False,
            "product_promotion_allowed": False,
        })
        raise


def source_check(plan_path=None):
    plan = load_plan(plan_path)
    return {
        "status": plan["status"],
        "training_enabled": plan["enabled"],
        "source_bundle_bound": plan["source_bundle"]["status"] == "BOUND",
        "source_bundle_status": plan["source_bundle"]["status"],
        "source_bundle_sha256": plan["source_plan_sha256"] if plan["enabled"] else None,
        "required_source_groups": plan["source_roles"],
        "source_qualified_groups": plan["source_roles"] if plan["enabled"] else {"train": 0, "development": 0},
        "candidates": sorted(plan["candidates"]),
        "qualified_candidates": sorted(plan["research_release"]["snapshots"]) if plan["enabled"] else [],
        "optimizer_updates_per_candidate": plan["optimizer"]["updates_per_candidate"],
        "training_forwards_per_candidate": plan["optimizer"]["training_forwards_per_candidate"],
        "model_parameters": plan["model"]["parameters"],
        "pack_bytes": plan["pack"]["total_bytes"],
        "training_input_schema": plan["training_input"]["schema"],
        "calibration_and_locked_test_available_to_training": False,
        "shared_parameters": plan["independence"]["model_parameters_shared"],
        "shared_optimizer": plan["independence"]["optimizer_state_shared"],
        "training_runs_per_candidate": plan["independence"]["training_runs_per_candidate"],
        "retries": plan["execution"]["retries"],
        "promotion_allowed": plan["promotion_allowed"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-check", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--plan", type=Path, help="protected data-repository training plan; the same complete contract is required")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--confirmation", type=Path, help="reviewed synthetic confirmation receipt")
    parser.add_argument("--candidate", choices=("VOSEN", "MERO"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    need(sum((args.source_check, args.execute)) == 1, "EXACT_ONE_STAGE")
    if args.source_check:
        print(json.dumps(source_check(args.plan), sort_keys=True))
    else:
        need(args.snapshot and args.candidate and args.output, "TRAIN_SNAPSHOT_CANDIDATE_OUTPUT_REQUIRED")
        run(args.snapshot, args.candidate, args.output, confirmation=args.confirmation, plan_path=args.plan)


if __name__ == "__main__":
    main()
