"""Metadata-only admission for a new native-request weak phone arm.

This module cannot reserve a fit or read waveform payloads. The old corpus is
opened only as JSON, and TRAIN roles are filtered before any row file access.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from . import budget, decoder, format as codec
from .model import ctc_minimum_frames

SCHEMA = "kws-weak-phone-training-protocol-v1"
VOCAB_SHA = "efea7dafa2393f2ec0b06eee371da02d832812378ea2f61d80ce48e909acc68b"
CANDIDATES = {"VOSEN": 1, "MERO": 2}
PADDLE_MAP = {"HH": "h", "EY1": "eɪ", "M": "m", "EH1": "ɛ", "R": "ɹ", "OW0": "oʊ", "OW1": "oʊ",
              "V": "v", "S": "s", "AH0": "ə", "N": "n", "IY1": "i", "B": "b", "Z": "z", "F": "f",
              "L": "l", "D": "d", "UW1": "uː", "AE1": "æ", "P": "p", "W": "w", "AA1": "ɑ", "SH": "ʃ",
              "T": "t", "K": "k", "AH1": "ʌ"}
DEFAULTS = {
    "schema": SCHEMA, "arm": budget.ARM,
    "adopts_for_noisy_request_training": True,
    "architecture": {"identity": "weak-phone-causal-fsmn-ctc-46010-v1", "mels": 40, "hidden": 96,
                     "blocks": 4, "left_memory": 4, "dropout": 0.1, "classes": 26, "blank_id": 0, "parameters": 46010},
    "input_geometry": {"sample_rate": 16000, "pcm": "signed-int16-little-endian-mono", "n_fft": 512,
                       "window": "periodic-hann", "window_samples": 400, "hop_samples": 160, "center": False,
                       "minimum_samples": 832, "maximum_samples": 256000, "trailing_padding": False,
                       "features": "40-HTK-triangular-log1p-power", "normalization": "mean-std-all-96-TRAIN-only-floor1e-5"},
    "training": {
        "seeds": {"MERO": 76001, "VOSEN": 76002}, "updates_per_fit": 2048, "max_fits": 2,
        "max_seconds_per_fit": 7200, "threads": 1, "model_initializations_per_fit": 1,
        "speech_training_forwards": 2048, "procedural_training_forwards": 2048,
        "export_torch_forwards": 96, "export_native_forwards": 96,
        "optimizer": {"name": "AdamW", "learning_rate": 0.00012, "weight_decay": 0.001, "max_grad_norm": 5.0},
        "loss": {"expression": "0.5*(nonempty_request_CTC/speech_frames+0.35*procedural_noise_mean_negative_log_blank)",
                 "zero_infinity": False, "speech_blank_loss_calls": 0, "teacher_calls": 0,
                 "ctc_exclusive_phone_gradients_and_latent_blank_alignment_disclosed": True},
        "sampling": "step-source-index=(step-1)%8;row-index=((step-1)//8)%12;source-and-row-IDs-sorted",
        "augmentation": {"gain": [0.75, 1.0, 1.25], "noise_snr_db": [20.0, 35.0], "peak_cap": 0.98, "time_change": False},
        "procedural_noise": {"recipe": "independent-gaussian-uniform-silence-v1", "samples": 32000,
                             "seed_bases": {"MERO": 7601000, "VOSEN": 7605000}},
        "selected_checkpoint": "final-2048-only", "automatic_retry": False,
    },
    "decoder": {"identity": decoder.IDENTITY, "margin": 1.0, "max_span_frames": 160, "cooldown_samples": 16000,
                "all_argmax_nonblank_runs_retained": True, "per_run_peak_margin": True,
                "trigger_span": "current_frame-first_target_phone_frame+1",
                "expiry_preserves_previous_argmax": True, "cooldown_suppression_consumes_run": True,
                "discontinuity_resets_all": True, "calibrated": False},
    "pack": {"magic": "KWSPH001", "version": 1, "header_bytes": 160, "pack_bytes": 225640,
             "parameter_floats": 46010, "payload_floats": 56370, "candidate_bound": True,
             "vocabulary_sha_bound": True, "protocol_sha_bound": True},
    "parity": {"rows": "all-original-TRAIN96", "atol": 0.0002, "rtol": 0.0002,
               "reloaded_saved_final_checkpoint": True, "whole_pcm": True},
    "scientific_scope": {"all_speech_evidence_status": "UNKNOWN", "supervision": "noisy-native-request-sequences",
                         "speech_binary_negative_labels": 0, "speech_empty_targets": 0, "human_gold": False,
                         "promotion_allowed": False, "source_qualified": False, "old_holdout_payload_access": False,
                         "teacher_or_kd": False, "mike13": "already-exposed-development-only-not-qualification"},
}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pin(path):
    path = Path(path).absolute()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def verify(item):
    need(isinstance(item, dict) and set(item) == {"path", "sha256", "bytes"}, "EXACT_FILE_PIN")
    path = Path(item["path"])
    need(path.is_absolute() and path.is_file() and type(item["bytes"]) is int and item["bytes"] > 0, "LOCAL_NONEMPTY_PINNED_FILE")
    need(re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) is not None and path.stat().st_size == item["bytes"]
         and sha(path) == item["sha256"], "PIN_CHANGED:" + str(path))
    return path


def read_pin(item):
    return json.loads(verify(item).read_bytes())


def short_pin(path, digest):
    path = Path(path)
    return {"path": str(path), "sha256": digest, "bytes": path.stat().st_size}


def project_native_tokens(engine_family, native_tokens):
    """No condition/word lookup: transform only actually observed native IDs."""
    need(isinstance(native_tokens, list) and native_tokens and all(isinstance(x, str) and x for x in native_tokens), "ACTUAL_NATIVE_TOKEN_SEQUENCE")
    if engine_family.startswith("coqui-fastpitch"):
        result, position = [], 0
        clusters = (("e", "ɪ"), ("o", "ʊ"), ("u", "ː"))
        while position < len(native_tokens):
            token = native_tokens[position]
            if token == " ":
                position += 1
                continue
            cluster = next((c for c in clusters if native_tokens[position:position + len(c)] == list(c)), None)
            if cluster is not None:
                result.append("".join(cluster))
                position += len(cluster)
            else:
                result.append("ɹ" if token == "r" else token)
                position += 1
        return result
    need("paddle" in engine_family, "ONLY_THE_TWO_ORIGINAL_NATIVE_REQUEST_FAMILIES")
    need(all(token in PADDLE_MAP for token in native_tokens), "EXPLICIT_STRESS_SENSITIVE_ARPABET_MAPPING_REQUIRED")
    return [PADDLE_MAP[token] for token in native_tokens]


def validate_dataset(protocol):
    dataset = read_pin(protocol["train_dataset"])
    vocabulary = read_pin(protocol["vocabulary"])
    need(protocol["vocabulary"]["sha256"] == VOCAB_SHA, "EXACT_FROZEN_25_PHONE_ORDER")
    units = vocabulary["units"]
    need(vocabulary["blank_id"] == 0 and len(units) == len(set(units)) == 26 and units[0] == "_CTC_BLANK_", "FULL_26_CLASS_VOCAB")
    original = read_pin(protocol["original_corpus"])
    audit = read_pin(protocol["source_request_audit"])
    original_train = {r["row_id"]: r for r in original["rows"] if r["role"] == "train"}
    audit_rows = {r["row_id"]: r for r in audit["rows"]}
    rows = dataset["rows"]
    need(len(rows) == len(original_train) == len(audit_rows) == 96
         and {r["row_id"] for r in rows} == set(original_train) == set(audit_rows), "ALL_AND_ONLY_ORIGINAL_TRAIN96")
    need(audit["all_checks_pass"] is True and not audit["errors"] and audit["audio_opened"] == audit["model_calls"] == 0,
         "READONLY_NATIVE_REQUEST_AUDIT")
    need(dataset["corpus"]["sha256"] == protocol["original_corpus"]["sha256"]
         and dataset["audit"]["sha256"] == protocol["source_request_audit"]["sha256"]
         and dataset["vocabulary"]["sha256"] == VOCAB_SHA, "ORIGINAL_REQUEST_PROVENANCE_CHAIN")
    train_root = Path(protocol["train_root"])
    need(train_root.is_absolute() and train_root.is_dir(), "ORIGINAL_TRAIN_ROOT")
    sources = {}
    for row in rows:
        old, checked = original_train[row["row_id"]], audit_rows[row["row_id"]]
        need(row["role"] == "train" and row["evidence_status"] == {"MERO": "UNKNOWN", "VOSEN": "UNKNOWN"}, "UNKNOWN_TRAIN_IDENTITY_PRESERVED")
        for key in ("source_id", "engine_family", "pcm_samples", "pcm_sha256", "wav", "evidence_status", "ancestor_ids"):
            need(row[key] == old[key], "ORIGINAL_TRAIN_ROW_CHANGED:" + key)
        for key in ("native_input_ids", "native_tokens", "actual_request_path", "actual_request_sha256",
                    "native_receipt_path", "native_receipt_sha256", "actual_input_ids_file_sha256"):
            need(row[key] == checked[key], "ACTUAL_NATIVE_REQUEST_IDENTITY_CHANGED:" + key)
        need(all(checked["checks"].values()), "EVERY_ORIGINAL_NATIVE_REQUEST_CHECK_REQUIRED")
        verify(short_pin(row["actual_request_path"], row["actual_request_sha256"]))
        verify(short_pin(row["native_receipt_path"], row["native_receipt_sha256"]))
        projected = project_native_tokens(row["engine_family"], row["native_tokens"])
        need(projected == row["target_units"] == checked["proposed_segmental_request_units"]
             and all(token in units[1:] for token in projected)
             and [units.index(token) for token in projected] == row["target_ids"], "REQUEST_DERIVED_TARGET_NOT_CONDITION_LABEL")
        minimum = ctc_minimum_frames(row["target_ids"])
        need(type(row["pcm_samples"]) is int and 832 <= row["pcm_samples"] <= 256000
             and 1 + (row["pcm_samples"] - 512) // 160 >= minimum, "CTC_METADATA_LENGTH_FEASIBILITY")
        wav = train_root / row["wav"]["path"]
        need(wav.resolve().is_relative_to(train_root.resolve()) and wav.is_file(), "EXISTING_ORIGINAL_TRAIN_WAV_PATH")
        sources.setdefault(row["source_id"], []).append(row)
    need(len(sources) == 8 and all(len(group) == 12 for group in sources.values()), "EIGHT_SOURCE_TWELVE_ROW_CROSSING")
    for group in sources.values():
        group.sort(key=lambda row: row["row_id"])
    return dataset, rows, units, sources


def validate(protocol_path, protocol_sha):
    item = short_pin(Path(protocol_path).absolute(), protocol_sha)
    protocol = read_pin(item)
    for key, expected in DEFAULTS.items():
        need(protocol.get(key) == expected, "FROZEN_WEAK_PHONE_SPEC:" + key)
    required = {"format.py", "model.py", "decoder.py", "protocol.py", "train.py", "budget.py"}
    implementation = protocol["implementation"]
    need(isinstance(implementation, list) and required <= {Path(x["path"]).name for x in implementation}, "ALL_NEW_IMPLEMENTATION_FILES_PINNED")
    for asset in implementation:
        verify(asset)
    here = Path(__file__).resolve().parent
    for name in required:
        need(any(Path(a["path"]).resolve() == here / name and a["sha256"] == sha(here / name) for a in implementation), "EXACT_LOCAL_NEW_COMPONENT:" + name)
    runtime = protocol["runtime"]
    verify(runtime["python"])
    need(set(("numpy", "torch")) <= set(runtime["packages"]) and runtime["files"], "PINNED_ACTUAL_TRAINING_RUNTIME")
    need(all(Path(path).is_absolute() and Path(path).is_dir() for path in runtime["import_paths"]), "LOCAL_RUNTIME_IMPORT_PATHS")
    for asset in runtime["files"]:
        verify(asset)
    verify(protocol["native_runner"])
    need(set(protocol["output_directories"]) == set(CANDIDATES)
         and len({str(Path(path).resolve()) for path in protocol["output_directories"].values()}) == 2
         and all(Path(path).is_absolute() for path in protocol["output_directories"].values()), "FROZEN_INDEPENDENT_CANDIDATE_OUTPUTS")
    budget.validate_baseline(protocol)
    dataset, rows, units, sources = validate_dataset(protocol)
    return protocol, dataset, rows, units, sources
