"""Independent fixed W5/W6 study admission; metadata-only, no old arm reopened.

Both recipes are fixed in one protocol and admitted before any new fit. The
reference is the closed W4 protocol; all shared source hashes remain immutable.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from research.english_kws_v7.learning_rate import protocol as reference_spec
from research.english_kws_v7.weak_phone.protocol import canonical, sha, pin, verify, read_pin, short_pin, project_native_tokens
from research.english_kws_v7.weak_phone.format import need
from research.english_kws_v7.weak_phone.model import ctc_minimum_frames
from . import budget

SCHEMA = "kws-step-size-training-protocol-v1"
PAIRING_REFERENCE_SHA = "5cdcf36ae30626f45fc614eefd8a398801afb9b97a83dcbe40479e15074a13e6"
SHARED_REFERENCE_SHA = "a6609a9f595046d831a31b931c18a9e7bfd4b8cf0737491c6318478a390b35d9"
STUDY_PLAN_SHA = "76d7845f0e89f0656fd99e383a7151674957f94c044f65ea2b69148839459e53"
VOCAB_SHA = reference_spec.VOCAB_SHA
CANDIDATES = dict(reference_spec.CANDIDATES)
ARMS = {"W5": "W5-frame-ctc-lr30-native-request-v1", "W6": "W6-frame-ctc-lr30-stepdown-native-request-v1"}
DEFAULTS = deepcopy(reference_spec.DEFAULTS)
DEFAULTS["schema"] = SCHEMA
DEFAULTS["arm"] = "W5-W6-step-size-native-request-ctc-v1"
DEFAULTS["training"]["max_fits"] = 4
DEFAULTS["training"]["optimizer"]["learning_rate"] = 0.0036
DEFAULTS["contrasts"] = {'W5': {'arm': 'W5-frame-ctc-lr30-native-request-v1',
        'comparison': 'Against W4: only constant learning rate .0012 to .0036.',
        'learning_rate_segments': [{'first_update': 1, 'last_update': 2048, 'lr': 0.0036}]},
 'W6': {'arm': 'W6-frame-ctc-lr30-stepdown-native-request-v1',
        'comparison': 'Against W5: only final 512 updates use the fixed tenfold step reduction.',
        'learning_rate_segments': [{'first_update': 1, 'last_update': 1536, 'lr': 0.0036},
                                   {'first_update': 1537, 'last_update': 2048, 'lr': 0.00036}],
        'not_conditional_on_w5_results': True}}
DEFAULTS["paired_control"] = {
    "reference_arm": "W4-frame-ctc-lr10-native-request-v1",
    "reference_protocol_sha256": PAIRING_REFERENCE_SHA,
    "W5_against_W4": "constant_learning_rate_0.0012_to_one_fixed_0.0036",
    "W6_against_W5": "only_updates_1537_through_2048_use_0.00036",
    "same_seeds_from_scratch": True,
    "same_model_frontend_loss_sampling_augmentation_noise_decoder_and_update_count": True,
    "warm_start_or_continuation": False,
    "previous_failed_arm_reopened": False,
    "W6_fixed_before_any_W5_result": True,
    "sequential_learning_rate_exploration_not_independent_confirmation": True,
}
DEFAULTS["reporting"] = {
    "identity": "every-step-existing-loss-lr-and-noise-seed-instrumentation-v1",
    "trace_rows_at_completion": 2048,
    "fields": ["step", "row_id", "source_id", "speech_frames", "target_units", "loss",
               "request_ctc_per_frame", "procedural_noise_blank", "learning_rate", "noise_seed"],
    "durable_per_step_journal": True,
    "additional_model_forwards": 0,
    "additional_ctc_evaluations": 0,
    "additional_optimizer_updates": 0,
    "additional_rng_draws": 0,
    "interpretation": "Existing pre-update loss scalars, actually used optimizer learning rate and existing noise seed; no extra model evaluation.",
}
DEFAULTS["paired_implementation_check"] = {
    "same_candidate_first_1536_step_records_exact": True,
    "step_1537_preupdate_losses_and_identity_exact_except_learning_rate": True,
    "earliest_possible_preupdate_loss_difference_step": 1538,
    "separate_metadata_only_check_after_all_final_returns": True,
    "new_forward_ctc_gradient_update_or_rng_calls": 0,
    "failure_invalidates_pairing_not_a_reason_to_retry_or_select": True,
}
DEFAULTS["contrast_pack_binding"] = {
    "header": "unchanged_KWSPH001_candidate_vocab_and_shared_study_protocol_SHA",
    "same_candidate_W5_W6_distinguished_by_header_alone": False,
    "whole_pack_SHA_manifest_contrast_and_fit_reservation_required": True,
}


def learning_rate_for_update(contrast, step):
    need(contrast in ARMS and type(step) is int and 1 <= step <= 2048, "FIXED_CONTRAST_AND_UPDATE_RANGE")
    segments = DEFAULTS["contrasts"][contrast]["learning_rate_segments"]
    matches = [segment for segment in segments if segment["first_update"] <= step <= segment["last_update"]]
    need(len(matches) == 1, "EXACTLY_ONE_PREDECLARED_LEARNING_RATE")
    return matches[0]["lr"]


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
    need(protocol["paired_w4_protocol"]["sha256"] == PAIRING_REFERENCE_SHA, "EXACT_CLOSED_W4_REFERENCE")
    reference = read_pin(protocol["paired_w4_protocol"])
    need(reference["schema"] == reference_spec.SCHEMA and reference["arm"] == "W4-frame-ctc-lr10-native-request-v1",
         "REFERENCE_IDENTITY_NEVER_REOPENED")
    for key in ("architecture", "input_geometry", "decoder", "pack", "parity", "scientific_scope",
                "train_dataset", "vocabulary", "original_corpus", "source_request_audit", "train_root", "runtime", "native_runner"):
        need(protocol[key] == reference[key], "PAIRED_FIELD_CHANGED:" + key)
    expected_training = deepcopy(reference["training"])
    expected_training["max_fits"] = 4
    expected_training["optimizer"]["learning_rate"] = 0.0036
    need(protocol["training"] == expected_training, "ONLY_PREDECLARED_STEP_SIZE_STUDY_VARIABLES")
    for asset in reference["implementation"]:
        verify(asset)
    need(reference["paired_w2_protocol"]["sha256"] == SHARED_REFERENCE_SHA, "EXACT_ORIGINAL_SHARED_CODE_CHAIN")
    shared = read_pin(reference["paired_w2_protocol"])
    for asset in shared["implementation"]:
        verify(asset)
    return reference


def validate_study_plan(protocol):
    need(protocol["study_plan"]["sha256"] == STUDY_PLAN_SHA, "PRE_FIT_JOINT_STUDY_PLAN")
    study = read_pin(protocol["study_plan"])
    need(study["schema"] == "kws-fixed-w5-w6-step-size-study-v1"
         and study["declared_before_any_w5_or_w6_fit"] is True
         and study["reference"] == protocol["paired_w4_protocol"]
         and study["contrasts"] == DEFAULTS["contrasts"], "BOTH_RECIPES_FIXED_BEFORE_ANY_NEW_RESULT")
    need(study["common"]["seeds"] == DEFAULTS["training"]["seeds"]
         and study["common"]["updates_per_fit"] == 2048
         and study["common"]["u_normalization_and_higher_lr_combination"] is False
         and study["global_budget"]["new_fits"] == 4
         and study["global_budget"]["new_updates"] == 8192, "BOUNDED_SEQUENTIAL_LR_EXPLORATION")
    return study


def validate(protocol_path, protocol_sha):
    protocol = read_pin(short_pin(Path(protocol_path).absolute(), protocol_sha))
    for key, expected in DEFAULTS.items():
        need(protocol.get(key) == expected, "FROZEN_STEP_SIZE_STUDY_SPEC:" + key)
    need(protocol["arm"] == budget.GROUP_ARM and ARMS == budget.ARMS, "EXACT_GROUP_AND_DISTINCT_FIT_ARM_IDENTITIES")
    validate_study_plan(protocol)
    reference = validate_pairing(protocol)
    required = {"protocol.py", "train.py", "budget.py"}
    implementation = protocol["implementation"]
    need(isinstance(implementation, list) and required <= {Path(item["path"]).name for item in implementation}, "ALL_NEW_STUDY_COMPONENTS_PINNED")
    for asset in implementation:
        verify(asset)
    here = Path(__file__).resolve().parent
    for name in required:
        need(any(Path(asset["path"]).resolve() == here / name and asset["sha256"] == sha(here / name) for asset in implementation),
             "EXACT_NEW_STEP_SIZE_COMPONENT:" + name)
    runtime = protocol["runtime"]
    verify(runtime["python"])
    need(set(("numpy", "torch")) <= set(runtime["packages"]) and runtime["files"], "PINNED_ACTUAL_TRAINING_RUNTIME")
    need(all(Path(path).is_absolute() and Path(path).is_dir() for path in runtime["import_paths"]), "LOCAL_RUNTIME_IMPORT_PATHS")
    for asset in runtime["files"]:
        verify(asset)
    verify(protocol["native_runner"])
    outputs = protocol["output_directories"]
    need(set(outputs) == set(ARMS) and all(set(outputs[contrast]) == set(CANDIDATES) for contrast in ARMS), "ALL_FOUR_FIXED_OUTPUTS")
    paths = [Path(outputs[contrast][candidate]) for contrast in ARMS for candidate in CANDIDATES]
    need(all(path.is_absolute() and path.resolve() == path for path in paths)
         and len(set(paths)) == 4, "FOUR_DISTINCT_ABSOLUTE_OUTPUT_LOCATIONS")
    old_outputs = {Path(path).resolve() for path in reference["output_directories"].values()}
    need(not any(path in old_outputs for path in paths), "NO_CLOSED_ARM_OUTPUT_REUSE")
    budget.validate_baseline(protocol)
    dataset, rows, units, sources = validate_dataset(protocol)
    return protocol, dataset, rows, units, sources
