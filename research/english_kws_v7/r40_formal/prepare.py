"""Prepare a private R40 registration around unchanged R35, without model calls.

This creates hash commitments only. Public registration, fixed-cut calibration
qualification, and blind-result publication are separate protected commits.
Nothing here releases a reserve voice or enables optimizer training.
"""
import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r40_formal.common import (BLIND, BLIND_ACCESS, BLIND_CUSTODY_SHA256, CAL, CUTS, DESIGN_SHA256,
                    ENCODER_RUNTIME, EXECUTION_BUDGET, FREEZE, HERE,
                    HISTORY_COUNT, HISTORY_SHA256, OBSERVER_PROTOCOL, OPEN_PROGRAM_INDEPENDENCE_SHA256, READOUT,
                    REQUEST_POLICY_SHA256, RESERVED_BLIND_DESIGN_SHA256, ROLES,
                    SOURCE_POLICY_SHA256, STAGE_SUPERVISION, STUDY_ID, TIMEOUTS, WORKER_ARCHIVE,
                    check_blind_custody, check_open_program_independence, check_preflight, frozen, need, protocol, read,
                    registration_commitment, sha, write)


def run(a):
    need(not any((a.study / name).exists() for name in
                 ("protocol.json", "registration.json", "public-registration.json")),
         "NEW_PROSPECTIVE_REGISTRATION_REQUIRED")
    for role in ROLES:
        need(not any((a.study / role / name).exists() for name in
                     ("SOURCE_STARTED.json", "native", "controls", "observations", "r35", "assessment")),
             "NO_FORMAL_AUDIO_BEFORE_REGISTRATION")
    prepared = read(a.study / "source/PREPARED.json")
    source = a.study / "source/study_source.py"
    source_plan = a.study / "source/source-plan.json"
    need(prepared.get("study_id") == STUDY_ID and prepared.get("actual_new_audio_calls") == 0
         and prepared.get("model_sessions") == 0 and prepared.get("training_authority") is False
         and prepared["source_implementation_sha256"] == sha(source)
         and prepared["source_plan_sha256"] == sha(source_plan)
         and prepared["history_sha256"] == sha(a.study / "history.json") == HISTORY_SHA256
         and len(read(a.study / "history.json")) == HISTORY_COUNT,
         "EXACT_UNOPENED_SOURCE_METADATA")
    need(set(prepared["preregistered"]) == set(ROLES), "BOTH_ROLES_PREPARED")
    check_blind_custody(a.study, prepared["preregistered"])
    check_open_program_independence(a.study)
    plan = read(source_plan)
    need(plan.get("execution_budget") == EXECUTION_BUDGET
         and plan.get("timeouts_seconds") == TIMEOUTS
         and plan.get("stage_supervision") == STAGE_SUPERVISION
         and sha(a.study / "source/policy.py") == SOURCE_POLICY_SHA256
         and sha(a.study / "source/request_policy.py") == REQUEST_POLICY_SHA256,
         "EXACT_NATIVE_POLICY_AND_COMPLETE_CALL_BUDGET")
    for role, size in ROLES.items():
        design = a.study / role / "design.json"
        expected = prepared["preregistered"][role]
        # The custodian supplies full-role metadata. Preparation commits raw
        # design bytes without parsing or exposing the reserved blind labels.
        # check_registration validates the complete design at formal execution.
        need(expected["planned"] == size
             and expected["design_sha256"] == sha(design)
             and isinstance(expected["batch_id"], str) and expected["batch_id"],
             "UNCHANGED_PRIVATE_DESIGN")
    runtime_path = a.study / "RUNTIME_PREFLIGHT.json"
    runtimes = check_preflight(read(a.runtime_preflight))
    for value in runtimes["runtimes"].values():
        need(sha(Path(value["executable"]).resolve()) == value["executable_sha256"],
             "UNCHANGED_PREFLIGHT_INTERPRETER")
    if runtime_path != a.runtime_preflight:
        need(not runtime_path.exists(), "NEW_PREFLIGHT_RECEIPT_REQUIRED")
        shutil.copyfile(a.runtime_preflight, runtime_path)
        runtime_path.chmod(0o600)
    need(sha(a.frozen / "target_calibration/freeze.json") == FREEZE, "ORIGINAL_R35_FREEZE")
    original = read(a.frozen / "target_calibration/freeze.json")
    expected_files = dict(original["sha256"], **{"target_calibration/freeze.json": FREEZE})
    if a.candidate.exists():
        frozen(a.candidate)
    else:
        a.candidate.mkdir(mode=0o700)
        for name, pin in expected_files.items():
            need(sha(a.frozen / name) == pin, "ORIGINAL_R35_COMPONENT:" + name)
            target = a.candidate / name
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            shutil.copyfile(a.frozen / name, target)
            target.chmod(0o600)
        write(a.candidate / "MODEL.json", {
            "schema": "kws-r35-frozen-candidate-v1", "files": expected_files,
            "upstream_freeze_sha256": FREEZE, "readout_sha256": READOUT,
            "cutoffs": CUTS, "threshold_refit_allowed": False,
            "formal_gate_authority": False, "training_authority": False})
        frozen(a.candidate)
    need(sha(a.observer_protocol) == OBSERVER_PROTOCOL, "ORIGINAL_OBSERVER_PROTOCOL")
    old = read(a.observer_protocol)
    value = {
        "schema": "kws-r35-prospective-g1-v1", "study_id": STUDY_ID,
        "candidate_model_sha256": sha(a.candidate / "MODEL.json"),
        "upstream_r35_freeze_sha256": FREEZE, "readout_sha256": READOUT,
        "fixed_cutoffs": CUTS, "role_sizes": ROLES,
        "encoder_runtime": ENCODER_RUNTIME,
        "calibration_rule": {"fit_thresholds": False, "wrong_named_acceptances_max": 0,
                             "own_support_per_engine_min": 1},
        "blind_rule": {"own_support_per_name_min": 10, "own_support_per_name_per_engine_min": 4,
                       "target_false_acceptances_max": 0, "target_non_target_denominator": 132},
        "observation_policy": {"all_four_original_returns_required": True,
            "missing_or_failed_return": "incomplete_batch_no_admission",
            "empty_asr_return": "retain_verbatim_diagnostic_keep_planned_row",
            "asr_consensus_is_truth": False,
            "decision_function": "unchanged_frozen_R35_acoustic_readout"},
        "held_blind_engine_required": True,
        "held_engine_scope": "absent_from_this_studys_calibration_not_historically_unseen",
        "source_implementation_sha256": sha(source),
        "source_policy_sha256": SOURCE_POLICY_SHA256,
        "request_policy_sha256": REQUEST_POLICY_SHA256,
        "reserved_blind_design_sha256": RESERVED_BLIND_DESIGN_SHA256,
        "design_sha256": DESIGN_SHA256, "blind_custody_sha256": BLIND_CUSTODY_SHA256,
        "open_program_independence_sha256": OPEN_PROGRAM_INDEPENDENCE_SHA256,
        "source_plan_sha256": sha(source_plan), "history_sha256": sha(a.study / "history.json"),
        "history_count": HISTORY_COUNT,
        "runtime_preflight": runtimes, "runtime_preflight_sha256": sha(runtime_path),
        "execution_budget": EXECUTION_BUDGET, "timeouts_seconds": TIMEOUTS,
        "stage_supervision": STAGE_SUPERVISION,
        "blind_design_access": BLIND_ACCESS,
        "source_parents": prepared["source_parents"],
        "observer_implementation_sha256": sha(a.observer_launcher),
        "worker_archive_sha256": WORKER_ARCHIVE,
        "upstream_observer_protocol_sha256": sha(a.observer_protocol),
        "identities": old["identities"], "worker_files": old["worker_files"],
        "native_initialization_sha256": old["native_initialization_sha256"],
        "verification_files": {name: sha(HERE / name) for name in
                               ("common.py", "run_stage.py", "verify_g1.py", "intake_g1.py")},
        "chronology": ["protected_registration_before_calibration_audio",
                       "passing_fixed_calibration_commit_before_blind_audio",
                       "protected_blind_result_before_cold_intake"],
        "cold_replay": {"source_calls": 0, "fresh_original_encoder_and_readout_passes": True,
                        "gate_bytes_identical": True, "automatic_retry": False},
        "limitations": [
            "Historical R35 development authority remains unchanged; this is a separate prospective study.",
            "R36 and R37 remain terminally stopped; subsequent diagnostics do not repair either study.",
            "The six calibration people and FastPitch/Paddle generator-parent assignments are prospectively committed; every native and canonical alias must be fresh against the complete post-terminator history.",
            "FastPitch receives the fixed native phoneme terminator policy before model invocation; Paddle and retained blind generators keep the same native requests.",
            "A passing full sequence uses 720 fresh R35 forwards per component, including the three planned cold validations; those passes are part of the preregistered budget, not retries.",
            "The twelve blind people remain unopened and disjoint from known opened people and the R35 fit roster; the twelve G5 people remain untouched.",
            "Physical-person overlap between earlier ARU donors and VCTK is unknown; prior native and canonical PCM hashes remain excluded.",
            "Released generator families may share VITS lineage; the held engine rule is relative to this calibration cohort.",
            "Synthetic G1 qualification does not measure real-user, far-field, device, or product performance."],
        "training_authority": False}
    write(a.study / "protocol.json", value)
    protocol_sha = sha(a.study / "protocol.json")
    protocol(a.study / "protocol.json", protocol_sha, a.candidate)
    registration = {
        "schema": "kws-r35-formal-registration-v1", "study_id": STUDY_ID,
        "protocol_sha256": protocol_sha,
        "candidate_model_sha256": value["candidate_model_sha256"],
        "source_implementation_sha256": value["source_implementation_sha256"],
        "observer_implementation_sha256": value["observer_implementation_sha256"],
        "source_plan_file": "source/source-plan.json",
        "source_plan_sha256": value["source_plan_sha256"],
        "history_file_sha256": value["history_sha256"],
        "source_parents": prepared["source_parents"],
        "preregistered": prepared["preregistered"], "training_authority": False}
    write(a.study / "registration.json", registration)
    commitment = registration_commitment(a.study, value)
    write(a.study / "public-registration.json", commitment)
    return commitment


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "candidate", "frozen", "observer-launcher", "observer-protocol", "runtime-preflight"):
        p.add_argument("--" + name, type=Path, required=True)
    return p


if __name__ == "__main__":
    import json
    print(json.dumps(run(parser().parse_args()), sort_keys=True))
