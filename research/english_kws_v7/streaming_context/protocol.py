"""Independent W7/W8 admission. Import/check never construct a model.

The fixed causal warmup and content CTC support address an observed reset
dependency. W4 is a closed reference, not a mathematically identical update
control: longer sequences consume different dropout draws. W7/W8 are paired.
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path

from research.english_kws_v7.learning_rate import protocol as reference_spec
from research.english_kws_v7.weak_phone.protocol import canonical, sha, pin, verify, read_pin, short_pin
from research.english_kws_v7.weak_phone.format import need
from . import budget

SCHEMA = "kws-streaming-context-training-protocol-v1"
PAIRING_REFERENCE_SHA = "5cdcf36ae30626f45fc614eefd8a398801afb9b97a83dcbe40479e15074a13e6"
SHARED_REFERENCE_SHA = "a6609a9f595046d831a31b931c18a9e7bfd4b8cf0737491c6318478a390b35d9"
DESIGN_SHA = "a03b4232e40bc09780edb17beff55a474fa31aa7bfb6e9193a659a5f2a6af8d2"
STUDY_PLAN_SHA = "db74a90e41360339561b0717d1392e38455398652e2613d80fec6a48ff170a78"
BOUNDARY_RESULT_SHA = "0afa4f6e95d57be01534adb0a819c984512fb8ec515298fde8ab76aee1ff056e"
VOCAB_SHA = reference_spec.VOCAB_SHA
CANDIDATES = dict(reference_spec.CANDIDATES)
ARMS = {"W7": "W7-content-window-native-request-ctc-v1", "W8": "W8-known-prefix-blank-native-request-ctc-v1"}
VIEWS = ("whole_original", "16000_zero_prefix_plus_whole_original")
PREFIX_SAMPLES, CONTENT_FRAME_START, PURE_PREFIX_FRAME_STOP = 16000, 100, 98

DEFAULTS = deepcopy(reference_spec.DEFAULTS)
DEFAULTS["schema"] = SCHEMA
DEFAULTS["arm"] = "W7-W8-streaming-context-native-request-ctc-v1"
DEFAULTS["training"]["max_fits"] = 4
DEFAULTS["training"]["export_torch_forwards"] = 192
DEFAULTS["training"]["export_native_forwards"] = 192
DEFAULTS["training"]["loss"] = {
    "expression_W7": "base=0.5*(nonempty_content_request_CTC/original_frames+0.35*procedural_noise_mean_negative_log_blank)",
    "expression_W8": "base+0.5*0.35*known_zero_prefix_frames_0_to_97_mean_negative_log_blank",
    "content_frame_start": 100, "prefix_frame_stop_exclusive": 98,
    "mixed_boundary_frames_never_blank_supervised": [98, 99],
    "zero_infinity": False, "speech_blank_loss_calls": 0, "teacher_calls": 0,
    "prefix_blank_computed_for_both_contrasts_from_same_speech_forward": True,
    "ctc_exclusive_phone_gradients_and_latent_blank_alignment_disclosed": True,
}
DEFAULTS["contrasts"] = {
    "W7": {"arm": ARMS["W7"], "prefix_blank_weight_inside_outer_half": 0.0},
    "W8": {"arm": ARMS["W8"], "prefix_blank_weight_inside_outer_half": 0.35},
}
DEFAULTS["context"] = {
    "exact_zero_prefix_samples": 16000, "frame_shift": 100,
    "full_causal_forward_without_reset_or_detach_at_content_boundary": True,
    "ctc_uses_all_and_only_original_content_frames": True,
    "normalization_from_original_unpadded_train96_only": True,
    "augmentation_before_prefix_original_pcm_only": True,
    "original_content_time_or_length_change": False,
    "pure_zero_full_buffer_frames": [0, 96], "pure_zero_effective_hann_frame": 97,
    "mixed_boundary_frames": [98, 99], "content_start_frame": 100,
    "known_prefix_blank_provenance": "programmatic_exact_zero_pcm_prefix",
    "original_maximum_samples_before_prefix": 240000,
}
DEFAULTS["parity"] = {
    "schema": "kws-streaming-context-two-view-export-parity-v1", "views": list(VIEWS),
    "rows_per_view": 96, "total_rows_per_model": 192, "atol": 0.0002, "rtol": 0.0002,
    "reloaded_saved_final_checkpoint": True, "whole_original_content_preserved": True,
    "full_stream_decoder_for_each_view": True, "additional_model_initializations": 0,
}
DEFAULTS["paired_control"] = {
    "reference_arm": "W4-frame-ctc-lr10-native-request-v1", "reference_protocol_sha256": PAIRING_REFERENCE_SHA,
    "W7_against_W4": "causal_warmup_and_CTC_support_change;longer_dropout_sequences_change_RNG_consumption;not_loss_only",
    "W8_against_W7": "only_add_fixed_known_prefix_blank_objective_from_the_same_speech_forward",
    "same_seeds_from_scratch": True, "warm_start_or_continuation": False,
    "previous_failed_arm_reopened": False, "W8_fixed_before_any_W7_result": True,
    "exposed_material_mechanistic_exploration_not_independent_confirmation": True,
}
DEFAULTS["reporting"] = {
    "identity": "all-step-context-loss-and-actual-input-custody-v1", "trace_rows_at_completion": 2048,
    "fields": ["step", "row_id", "source_id", "original_speech_frames", "total_speech_frames", "target_units",
               "loss", "base_loss", "request_ctc_per_original_frame", "procedural_noise_blank", "known_prefix_blank",
               "weighted_prefix_contribution", "learning_rate", "noise_seed", "augmented_original_pcm_sha256",
               "prefixed_pcm_sha256", "procedural_noise_pcm_sha256"],
    "durable_per_step_journal": True, "initial_state_sha_before_first_optimizer_update": True,
    "additional_model_forwards": 0, "additional_ctc_evaluations": 0,
    "additional_optimizer_updates": 0, "additional_rng_draws": 0,
}
DEFAULTS["paired_implementation_check"] = {
    "same_candidate_initial_state_and_normalization_hashes_exact": True,
    "all2048_augmented_original_prefixed_noise_input_hashes_and_identity_fields_exact": True,
    "first_step_request_noise_and_prefix_loss_components_exact": True,
    "later_losses_not_required_equal_after_objective_changes_updates": True,
    "new_forward_ctc_gradient_update_or_rng_calls": 0,
    "failure_invalidates_pairing_without_retry_or_selection": True,
}
DEFAULTS["contrast_pack_binding"] = {
    "header": "unchanged_KWSPH001_candidate_vocab_and_shared_study_protocol_SHA",
    "same_candidate_W7_W8_distinguished_by_header_alone": False,
    "whole_pack_SHA_manifest_contrast_and_fit_reservation_required": True,
}


def prefix_blank_weight(contrast):
    need(contrast in ARMS, "FIXED_STREAMING_CONTEXT_CONTRAST")
    return DEFAULTS["contrasts"][contrast]["prefix_blank_weight_inside_outer_half"]


def validate_dataset(protocol):
    # Pure fixed data admission; never invoke the closed W4 launcher/validator.
    dataset, rows, units, sources = reference_spec.validate_dataset(protocol)
    need(all(row["pcm_samples"] <= 240000 for row in rows), "FULL16000_PREFIX_WITHIN_ORIGINAL_MODEL_CAP")
    return dataset, rows, units, sources


def validate_pairing(protocol):
    need(protocol["paired_w4_protocol"]["sha256"] == PAIRING_REFERENCE_SHA, "EXACT_CLOSED_W4_REFERENCE")
    reference = read_pin(protocol["paired_w4_protocol"])
    need(reference["schema"] == reference_spec.SCHEMA and reference["arm"] == "W4-frame-ctc-lr10-native-request-v1", "CLOSED_REFERENCE_IDENTITY")
    for key in ("architecture", "input_geometry", "decoder", "pack", "scientific_scope", "train_dataset", "vocabulary",
                "original_corpus", "source_request_audit", "train_root", "runtime", "native_runner"):
        need(protocol[key] == reference[key], "UNCHANGED_REFERENCE_FIELD:" + key)
    expected = deepcopy(reference["training"])
    expected.update(max_fits=4, export_torch_forwards=192, export_native_forwards=192,
                    loss=deepcopy(DEFAULTS["training"]["loss"]))
    need(protocol["training"] == expected, "ONLY_FIXED_CONTEXT_STUDY_TRAINING_CHANGES")
    for asset in reference["implementation"]:
        verify(asset)
    need(reference["paired_w2_protocol"]["sha256"] == SHARED_REFERENCE_SHA, "EXACT_SHARED_CODE_CHAIN")
    shared = read_pin(reference["paired_w2_protocol"])
    for asset in shared["implementation"]:
        verify(asset)
    return reference


def validate_admission(protocol):
    need(protocol["conditional_design"]["sha256"] == DESIGN_SHA
         and protocol["study_plan"]["sha256"] == STUDY_PLAN_SHA
         and protocol["boundary_diagnostic"]["sha256"] == BOUNDARY_RESULT_SHA, "FIXED_PRE_DIAGNOSTIC_DESIGN_AND_OBSERVED_GATE")
    design = read_pin(protocol["conditional_design"])
    study = read_pin(protocol["study_plan"])
    diagnostic = read_pin(protocol["boundary_diagnostic"])
    need(design["schema"] == "kws-context-conditional-study-design-v1"
         and design["evaluation_prefit"]["views"] == list(VIEWS)
         and design["joint_execution"]["fits"] == 4 and design["joint_execution"]["updates_per_fit"] == 2048,
         "PRE_DIAGNOSTIC_FIXED_CONDITIONAL_STUDY")
    need(study["schema"] == "kws-streaming-context-joint-study-plan-v1"
         and study["status"] == "JOINT_FOUR_FIT_DESIGN_FROZEN_BEFORE_FIRST_FIT"
         and study["conditional_design_registered_before_boundary_calls"] == protocol["conditional_design"]
         and study["boundary_result"] == protocol["boundary_diagnostic"]
         and study["reference_w4_protocol"] == protocol["paired_w4_protocol"]
         and study["contrasts"] == DEFAULTS["contrasts"] and study["design"] == design
         and study["W8_independent_of_W7_acoustic_results"] is True and study["stop_after_registered_study"] is True,
         "JOINT_FOUR_FIT_PLAN_IDENTITY")
    need(study["global_before"] == {"fits": 12, "updates": 24576}
         and study["global_after_all_four"] == {"fits": 16, "updates": 32768, "remaining_fits": 0, "remaining_updates": 0},
         "FINAL_REGISTERED_FOUR_FITS_GLOBAL_CAP")
    need(diagnostic["status"] == "PASS_FIXED_ARITHMETIC_GATE" and diagnostic["prospective_mechanistic_admission"] == "PASS"
         and diagnostic["planned_rows"] == diagnostic["passing_rows"] == 192
         and diagnostic["counts"]["native_zero_exit_returns"] == diagnostic["counts"]["mathematical_readouts_completed"] == 192,
         "ACTUAL_COMPLETE_BOUNDARY_GATE_REQUIRED")
    for candidate in CANDIDATES:
        value = diagnostic["models"][candidate]
        need(value["planned_rows"] == value["completed_mathematical_rows"] == value["rf_allclose_pass_rows"] == 96
             and value["prospective_existence_gate_at_least_one_row"] is True
             and value["prospective_existence_gate_qualifying_row_ids"], "EACH_CANDIDATE_OBSERVED_WITNESS")
    return study


def validate(protocol_path, protocol_sha):
    protocol = read_pin(short_pin(Path(protocol_path).absolute(), protocol_sha))
    for key, expected in DEFAULTS.items():
        need(protocol.get(key) == expected, "FROZEN_STREAMING_CONTEXT_SPEC:" + key)
    need(protocol["arm"] == budget.GROUP_ARM and ARMS == budget.ARMS, "DISTINCT_STUDY_AND_FIT_ARM_IDENTITIES")
    validate_admission(protocol)
    reference = validate_pairing(protocol)
    required = {"protocol.py", "train.py", "budget.py", "operations.py"}
    implementation = protocol["implementation"]
    need(isinstance(implementation, list) and required <= {Path(a["path"]).name for a in implementation}, "ALL_NEW_COMPONENTS_PINNED")
    for asset in implementation:
        verify(asset)
    here = Path(__file__).resolve().parent
    for name in required:
        need(any(Path(a["path"]).resolve() == here / name and a["sha256"] == sha(here / name) for a in implementation), "EXACT_NEW_COMPONENT:" + name)
    runtime = protocol["runtime"]
    verify(runtime["python"])
    need({"numpy", "torch"} <= set(runtime["packages"]) and runtime["files"], "PINNED_TRAINING_RUNTIME")
    need(all(Path(s).is_absolute() and Path(s).is_dir() for s in runtime["import_paths"]), "LOCAL_IMPORT_PATHS")
    for asset in runtime["files"]:
        verify(asset)
    verify(protocol["native_runner"])
    outputs = protocol["output_directories"]
    need(set(outputs) == set(ARMS) and all(set(outputs[c]) == set(CANDIDATES) for c in ARMS), "ALL_FOUR_FIXED_OUTPUTS")
    paths = [Path(outputs[c][k]) for c in ARMS for k in CANDIDATES]
    need(all(path.is_absolute() and path.resolve() == path for path in paths) and len(set(paths)) == 4, "FOUR_CANONICAL_NEW_OUTPUTS")
    need(not set(paths) & {Path(s).resolve() for s in reference["output_directories"].values()}, "NO_CLOSED_ARM_OUTPUT_REUSE")
    budget.validate_baseline(protocol)
    dataset, rows, units, sources = validate_dataset(protocol)
    return protocol, dataset, rows, units, sources
