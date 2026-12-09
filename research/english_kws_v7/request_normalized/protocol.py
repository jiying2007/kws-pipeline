"""Independent W3 admission with a fixed paired W2 scientific control.

No old protocol guard is monkeypatched or invoked. Original TRAIN admission is
repeated under this new identity; shared parsing/projection helpers are pure.
Import/check do not read PCM payloads or construct a neural model.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from research.english_kws_v7.weak_phone import protocol as reference_spec
from research.english_kws_v7.weak_phone.protocol import canonical, sha, pin, verify, read_pin, short_pin, project_native_tokens
from research.english_kws_v7.weak_phone.format import need
from research.english_kws_v7.weak_phone.model import ctc_minimum_frames
from . import budget

SCHEMA = "kws-request-normalized-training-protocol-v1"
PAIRING_REFERENCE_SHA = "a6609a9f595046d831a31b931c18a9e7bfd4b8cf0737491c6318478a390b35d9"
VOCAB_SHA = reference_spec.VOCAB_SHA
CANDIDATES = dict(reference_spec.CANDIDATES)
DEFAULTS = deepcopy(reference_spec.DEFAULTS)
DEFAULTS["schema"] = SCHEMA
DEFAULTS["arm"] = "W3-target-normalized-native-request-ctc-v1"
DEFAULTS["training"]["loss"]["expression"] = "0.5*(nonempty_request_CTC/target_units+0.35*procedural_noise_mean_negative_log_blank)"
DEFAULTS["paired_control"] = {
    "reference_arm": "W2-native-request-phoneme-ctc-v1",
    "reference_protocol_sha256": PAIRING_REFERENCE_SHA,
    "sole_optimization_change": "speech_CTC_denominator_frames_T_to_target_units_U",
    "same_seeds_from_scratch": True,
    "same_model_frontend_optimizer_sampling_augmentation_noise_and_update_count": True,
    "warm_start_or_continuation": False,
    "previous_failed_arm_reopened": False,
}
DEFAULTS["reporting"] = {
    "identity": "every-step-existing-loss-instrumentation-v1",
    "trace_rows_at_completion": 2048,
    "fields": ["step", "row_id", "source_id", "speech_frames", "target_units", "loss", "request_ctc_per_target_unit", "procedural_noise_blank"],
    "durable_per_step_journal": True,
    "additional_model_forwards": 0,
    "additional_ctc_evaluations": 0,
    "additional_optimizer_updates": 0,
    "additional_rng_draws": 0,
    "interpretation": "Instrumentation change only; do not treat W2 every-64-step samples as a complete TRAIN learning curve.",
}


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


def validate_pairing(protocol):
    need(protocol["paired_w2_protocol"]["sha256"] == PAIRING_REFERENCE_SHA, "EXACT_PAIRED_W2_PROTOCOL")
    reference = read_pin(protocol["paired_w2_protocol"])
    need(reference["schema"] == reference_spec.SCHEMA and reference["arm"] == "W2-native-request-phoneme-ctc-v1",
         "CLOSED_W2_REFERENCE_ONLY")
    for key in ("architecture", "input_geometry", "decoder", "pack", "parity", "scientific_scope",
                "train_dataset", "vocabulary", "original_corpus", "source_request_audit", "train_root", "runtime", "native_runner"):
        need(protocol[key] == reference[key], "PAIRED_FIELD_CHANGED:" + key)
    expected_training = deepcopy(reference["training"])
    expected_training["loss"]["expression"] = DEFAULTS["training"]["loss"]["expression"]
    need(protocol["training"] == expected_training, "ONLY_CTC_NORMALIZATION_MAY_CHANGE")
    for asset in reference["implementation"]:
        verify(asset)
    return reference


def validate(protocol_path, protocol_sha):
    protocol = read_pin(short_pin(Path(protocol_path).absolute(), protocol_sha))
    for key, expected in DEFAULTS.items():
        need(protocol.get(key) == expected, "FROZEN_W3_SPEC:" + key)
    need(protocol["arm"] == budget.ARM, "NEW_W3_SHARED_LEDGER_IDENTITY")
    reference = validate_pairing(protocol)
    required = {"loss.py", "protocol.py", "train.py", "budget.py"}
    implementation = protocol["implementation"]
    need(isinstance(implementation, list) and required <= {Path(x["path"]).name for x in implementation}, "ALL_NEW_W3_IMPLEMENTATION_PINNED")
    for asset in implementation:
        verify(asset)
    here = Path(__file__).resolve().parent
    for name in required:
        need(any(Path(asset["path"]).resolve() == here / name and asset["sha256"] == sha(here / name) for asset in implementation),
             "EXACT_NEW_W3_COMPONENT:" + name)
    runtime = protocol["runtime"]
    verify(runtime["python"])
    need(set(("numpy", "torch")) <= set(runtime["packages"]) and runtime["files"], "PINNED_ACTUAL_TRAINING_RUNTIME")
    need(all(Path(path).is_absolute() and Path(path).is_dir() for path in runtime["import_paths"]), "LOCAL_RUNTIME_IMPORT_PATHS")
    for asset in runtime["files"]:
        verify(asset)
    verify(protocol["native_runner"])
    need(set(protocol["output_directories"]) == set(CANDIDATES)
         and len({str(Path(path).resolve()) for path in protocol["output_directories"].values()}) == 2
         and all(Path(path).is_absolute() for path in protocol["output_directories"].values()), "NEW_INDEPENDENT_W3_OUTPUTS")
    old_outputs = {Path(path).resolve() for path in reference["output_directories"].values()}
    need(not any(Path(path).resolve() in old_outputs for path in protocol["output_directories"].values()), "NO_OLD_MODEL_OUTPUT_REUSE")
    budget.validate_baseline(protocol)
    dataset, rows, units, sources = validate_dataset(protocol)
    return protocol, dataset, rows, units, sources
