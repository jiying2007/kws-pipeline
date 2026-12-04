"""Exact identities for the prospective R40 terminator-policy frozen-R35 G1.

This study does not modify the historical R35 experiment or grant training
authority. Source generation, observation, scoring and admission have separate
first-attempt records. Private design bytes are committed through their hashes.
"""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import wave

HERE = Path(__file__).resolve().parent
STUDY_ID = "r40-g1-fixed-r35-phoneme-terminator-20261204"
CAL, BLIND = "scorer_calibration", "scorer_blind"
ROLES = {CAL: 72, BLIND: 144}
NAMES = ("MERO", "MIRO", "NERO", "MEMO", "VOSEN", "BOSEN_S", "VOZEN", "BOSEN_Z")
OPEN = ("HEY", "PARTIAL", "OPEN_HEY", "OPEN_PLAIN")
PROVIDERS = ("qwen", "whisper", "parakeet", "phoneme")
CUTS = dict(zip(NAMES, (.15, 0., 0., 0., .15, 0., 0., 0.)))
FREEZE = "4d726f47644ea36e86e4cd6f38b408121c923717e3713942eca7579ff888f008"
READOUT = "8234b75c1ac3dbc7f4b70fbcb9690eacccb6b00790cd0564fa84ee267b78a146"
WORKER_ARCHIVE = "0fb6807b7865ed66d2a2e966ff35eee45781b41860e66fe06e8ca298b10dbfd2"
OBSERVER_PROTOCOL = "536974f7578873aa1179d021050b1d84233dac276d7d52e34727a70df839ffdf"
OBSERVER_CONTRACT = "8336feafbb0f3767121fdcdb7afaab49f3e3efd01dad9451c4670048ca05fb9c"
HISTORY_SHA256 = "bb0d9eef81737390ed56b99fed5d0e745ec3116c3a644b6e88e18f0228a501f0"
HISTORY_COUNT = 14299
SOURCE_POLICY_SHA256 = "54df7e5c4b5c2503f91ab31e8854db45e143804a093f66314d671e19a3cb9568"
REQUEST_POLICY_SHA256 = "c7fc039f45f1f2df0a524264d54c9a7980943658f69c7c6d79a5edb9746ea0dc"
RESERVED_BLIND_DESIGN_SHA256 = "c33d637854d6d27992c0068053281d086ded3354a949c5d0fcf788da9a2d894e"
DESIGN_SHA256 = {CAL: "f397ecb9bc4bcb72adadd9d3afa63bb32af0b35b27c22e07d42bb519444e7ee7",
                 BLIND: "5c9e0faa9b6da14b116626d72d59d05321e2755f3276333cf8067ce21d9ae43a"}
BLIND_CUSTODY_SHA256 = "7a5c83cab17e8c456440db0454e9552160ab66f3a4b491becdf8c546a33292bb"
OPEN_PROGRAM_INDEPENDENCE_SHA256 = "1e90162c75e7183157d2c87d3b3a5140fa44ec070e00867e07d10f7216c9d26e"
EXECUTION_BUDGET = {
    "source_by_role": dict(ROLES), "source_total": 216,
    "source_utterances_by_engine": {"FastPitch": 36, "Paddle": 108, "Piper": 72},
    "source_forwards_by_engine": {"FastPitch": {"acoustic": 36, "vocoder": 36},
                                  "Paddle": {"acoustic": 108, "vocoder": 108},
                                  "Piper": {"onnx": 72}},
    "source_forward_total": 360, "source_forwards_by_role": {CAL: 144, BLIND: 216},
    "observer_per_provider": dict.fromkeys(PROVIDERS, 216), "observer_total": 864,
    "initial_r35": dict.fromkeys(("english", "native", "score"), 216),
    "calibration_cold": dict.fromkeys(("english", "native", "score"), 72),
    "blind_evaluation_cold": dict.fromkeys(("english", "native", "score"), 216),
    "intake_cold": dict.fromkeys(("english", "native", "score"), 216),
    "r35_total_per_component": 720, "r35_total": 2160,
    "source_calls_during_cold": 0, "automatic_retry": False}
TIMEOUTS = {
    "source": {"initialization": 600, "row": 180, "role": 1800},
    "observer_phases": {"preflight": 300, "initialize": 600, "prepare": 120,
                        "forward": 180, "materialize": 120, "seal": 120},
    "encoder_stage": 1800, "cold_intake": 10800, "runtime_import": 45,
    "cancellation_grace": {"stage_child": 1, "cold_stage_parent": 5,
                           "intake_verifier": 9, "entry_intake": 13}}
STAGE_SUPERVISION = {"schema": "kws-r40-r35-stage-supervision-v1", "child_processes": 1,
                     "process_group_timeout_seconds": 1800, "automatic_retry": False,
                     "parent_loads_models": False, "first_returns_before_qualification": True}
BLIND_ACCESS = {"before_public_passing_calibration": "hash_and_custodian_metadata_only",
                "full_rows_require_verified_public_calibration": True,
                "observer_and_encoder_read_designs": False}
RUNTIME_IMPORTS = {"verifier": ("numpy", "scipy.signal"),
                   "encoder": ("numpy", "torch", "transformers")}
PREFLIGHT_SCRIPT = """
import hashlib, importlib, importlib.metadata, json, pathlib, sys
role, names = sys.argv[1], sys.argv[2:]
for name in names:
    importlib.import_module(name)
print(json.dumps({"schema":"kws-r40-runtime-import-preflight-v1", "role":role,
    "executable":sys.executable,
    "executable_sha256":hashlib.sha256(pathlib.Path(sys.executable).resolve().read_bytes()).hexdigest(),
    "imports":names,
    "versions":{name:importlib.metadata.version(name.split('.')[0]) for name in names},
    "model_calls":0, "source_calls":0}, sort_keys=True))
"""
BLAS_ENVIRONMENT = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
ENCODER_RUNTIME = {
    kind: {"torch_intraop_threads": intraop, "torch_interop_threads": 1,
           "blas_environment": dict(BLAS_ENVIRONMENT)}
    for kind, intraop in (("english", 1), ("native", 4))}
HEX64 = re.compile(r"[a-f0-9]{64}\Z")
HEX32 = re.compile(r"[a-f0-9]{32}\Z")


def need(value, message):
    if not value:
        raise ValueError(message)


def regular(path):
    path = Path(path)
    need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), "REGULAR_FILE")
    return path


def sha(path):
    with regular(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pairs(items):
    result = {}
    for key, value in items:
        need(key not in result, "DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def read(path):
    return json.loads(regular(path).read_bytes(), object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")))


def write(path, value):
    path = Path(path)
    need(not path.exists() and not any(p.is_symlink() for p in path.parents), "NEW_OUTPUT_REQUIRED")
    with path.open("xb") as stream:
        os.chmod(path, 0o600)
        stream.write((json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                                allow_nan=False) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())


def runtime_preflight(python, role):
    """Import in the owning interpreter, before registration or any model load."""
    need(role in RUNTIME_IMPORTS, "PREFLIGHT_RUNTIME_ROLE")
    path = Path(python).absolute()
    need(path.is_file(), "PREFLIGHT_PYTHON_REQUIRED")
    command = [str(path), "-I", "-B", "-c", PREFLIGHT_SCRIPT, role, *RUNTIME_IMPORTS[role]]
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=TIMEOUTS["runtime_import"], check=True)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        detail = getattr(error, "stderr", None) or b""
        if isinstance(detail, bytes):
            detail = detail.decode("utf-8", errors="replace")
        raise ValueError("R40_" + role.upper() + "_IMPORT_PREFLIGHT_FAILED: "
                         + str(path) + "; no model/source call; " + detail[-2000:]) from error
    value = json.loads(result.stdout, object_pairs_hook=pairs)
    validate_runtime_preflight(value, role)
    need(value["executable"] == str(path), "PREFLIGHT_OWNING_INTERPRETER")
    return value


def validate_runtime_preflight(value, role):
    need(isinstance(value, dict) and value.get("schema") == "kws-r40-runtime-import-preflight-v1"
         and value.get("role") == role and value.get("imports") == list(RUNTIME_IMPORTS[role])
         and isinstance(value.get("executable"), str) and Path(value["executable"]).is_absolute()
         and HEX64.fullmatch(value.get("executable_sha256", ""))
         and set(value.get("versions", {})) == set(RUNTIME_IMPORTS[role])
         and all(isinstance(v, str) and v for v in value["versions"].values())
         and type(value.get("model_calls")) is int and value["model_calls"] == 0
         and type(value.get("source_calls")) is int and value["source_calls"] == 0,
         "BOUND_IMPORT_ONLY_PREFLIGHT")


def preflight_receipt(verifier_python, encoder_python):
    return {"schema": "kws-r40-prospective-runtime-preflight-v1", "study_id": STUDY_ID,
            "common_sha256": sha(HERE / "common.py"),
            "runtimes": {role: runtime_preflight(path, role) for role, path in
                         (("verifier", verifier_python), ("encoder", encoder_python))},
            "source_calls": 0, "model_calls": 0, "training_authority": False}


def check_preflight(value):
    need(isinstance(value, dict) and value.get("schema") == "kws-r40-prospective-runtime-preflight-v1"
         and value.get("study_id") == STUDY_ID and value.get("common_sha256") == sha(HERE / "common.py")
         and set(value.get("runtimes", {})) == set(RUNTIME_IMPORTS)
         and type(value.get("source_calls")) is int and value["source_calls"] == 0
         and type(value.get("model_calls")) is int and value["model_calls"] == 0
         and value.get("training_authority") is False, "COMPLETE_PREAUDIO_RUNTIME_PREFLIGHT")
    for role, runtime in value["runtimes"].items():
        validate_runtime_preflight(runtime, role)
    return value


def check_preflight_file(study, p):
    path = Path(study) / "RUNTIME_PREFLIGHT.json"
    need(sha(path) == p["runtime_preflight_sha256"]
         and read(path) == p["runtime_preflight"], "REGISTERED_PREAUDIO_PREFLIGHT_FILE")
    value = check_preflight(p["runtime_preflight"])
    for runtime in value["runtimes"].values():
        need(sha(Path(runtime["executable"]).resolve()) == runtime["executable_sha256"],
             "UNCHANGED_PREFLIGHT_INTERPRETER")
    return value


def require_runtime(p, role, executable):
    """A later verifier/encoder must use the interpreter that actually imported."""
    value = check_preflight(p["runtime_preflight"])["runtimes"][role]
    need(str(Path(executable).absolute()) == value["executable"]
         and sha(Path(executable).resolve()) == value["executable_sha256"],
         "REGISTERED_OWNING_RUNTIME:" + role)
    if str(Path(sys.executable).absolute()) == value["executable"]:
        from importlib import metadata
        need({name: metadata.version(name.split(".")[0]) for name in RUNTIME_IMPORTS[role]}
             == value["versions"], "UNCHANGED_IMPORTED_RUNTIME_PACKAGES:" + role)


def check_blind_custody(study, preregistered):
    """Verify the fixed metadata transformation; never parse a protected row."""
    study = Path(study)
    path = study / "source/BLIND_CUSTODY.json"
    need(sha(path) == BLIND_CUSTODY_SHA256, "EXACT_R40_BLIND_CUSTODY_RECEIPT")
    value = read(path)
    need(value.get("schema") == "kws-r40-blind-metadata-custody-receipt-v1"
         and value.get("status") == "COMPLETE_METADATA_TRANSFORM_NO_EXECUTION"
         and value.get("study_id") == STUDY_ID
         and value.get("planned_rows") == 144 and value.get("planned_physical_parents") == 12
         and value.get("planned_conditions") == value.get("rows_per_parent") == 12
         and value.get("engine_rows") == {"paddlespeech-fastspeech2-vctk-pwgan": 72, "piper-vctk-medium": 72}
         and value.get("new_study_first_generation_not_R37_resume") is True
         and value.get("formal_G1_passed") is False and value.get("training_authority") is False
         and value.get("execution_authority") is False, "COMPLETE_R40_BLIND_METADATA_SCOPE")
    for name in ("source_calls", "model_calls", "audio_reads", "original_file_mutations", "policy_changed_rows",
                 "protected_G5_identity_parses", "raw_model_result_reads"):
        need(type(value.get(name)) is int and value[name] == 0, "NO_PROTECTED_EXECUTION:" + name)
    invariants = ("old_file_unchanged", "roster_equal", "parent_engine_sid_equal", "condition_queue_equal",
                  "native_programs_equal_ignoring_seed", "native_sampling_parameters_equal", "row_order_preserved",
                  "original_unknown_fields_preserved", "source_policy_identity_on_all_blind", "G5_fields_not_parsed",
                  "all_historical_input_bytes_unchanged", "old_R37_terminal_state_not_resumed")
    need(set(value.get("invariants", {})) == set(invariants)
         and all(value["invariants"][key] is True for key in invariants), "EXACT_RESERVED_BLIND_EQUIVALENCE")
    exclusions = value.get("exclusion_checks", {})
    for name in ("calibration_vs_historical_ids", "calibration_vs_historical_seeds", "blind_vs_historical_ids",
                 "blind_vs_historical_seeds", "calibration_vs_blind_ids", "calibration_vs_blind_seeds",
                 "calibration_vs_blind_parents"):
        need(type(exclusions.get(name)) is int and exclusions[name] == 0, "CUSTODIAN_SOURCE_EXCLUSIONS:" + name)
    for role, count in (("calibration", 72), ("blind", 144)):
        need(exclusions.get(role + "_unique_ids") == exclusions.get(role + "_unique_seeds") == count,
             "COMPLETE_UNIQUE_CUSTODIAN_ENVELOPE")
    need(exclusions.get("old_protected144_identifiers_and_seeds_all_in_historical_registry") is True
         and exclusions.get("exact_CAL6_matches_independent_eligibility_handoff") is True
         and exclusions.get("new_batch_id_distinct_from_old_and_CAL") is True,
         "CUSTODIAN_FIXED_ALLOCATION_AND_HISTORY")
    commitments = value["semantics_commitments"]
    for name in ("projection", "roster", "native_script_queue"):
        old, new = commitments["old_" + name + "_sha256"], commitments["new_" + name + "_sha256"]
        need(HEX64.fullmatch(old) and old == new, "BLIND_SEMANTIC_COMMITMENT:" + name)
    need(value["original_blind_design"]["sha256"] == RESERVED_BLIND_DESIGN_SHA256
         and preregistered[BLIND]["batch_id"] == value["new_batch_id"], "RESERVED_BLIND_ORIGIN_AND_BATCH")
    for role, field in ((CAL, "calibration_design"), (BLIND, "new_blind_design")):
        design = study / role / "design.json"
        pin = value[field]
        need(pin["sha256"] == DESIGN_SHA256[role] == preregistered[role]["design_sha256"] == sha(design)
             and pin["bytes"] == design.stat().st_size and preregistered[role]["planned"] == ROLES[role],
             "LOCAL_FULL_DESIGN_CUSTODY_BYTES:" + role)
    return value


def check_open_program_independence(study):
    """Consume the fixed custodian comparison, never the protected programs."""
    study = Path(study)
    path = study / "source/OPEN_PROGRAM_INDEPENDENCE.json"
    need(sha(path) == OPEN_PROGRAM_INDEPENDENCE_SHA256, "EXACT_R40_OPEN_PROGRAM_INDEPENDENCE_RECEIPT")
    value = read(path)
    need(value.get("schema") == "kws-r40-open-program-independence-v1"
         and value.get("status") == "PASS_SHARED_ENGINE_OPEN_PROGRAM_INDEPENDENCE"
         and value.get("study_id") == STUDY_ID
         and value.get("custody_receipt", {}).get("sha256") == BLIND_CUSTODY_SHA256
         and value.get("all_original_parent_open_rows_included") is True
         and value.get("open_policy_is_identity_in_both_roles") is True
         and value.get("input_files_unchanged") is True
         and value.get("protected_rows_or_individual_scripts_emitted") is False
         and value.get("formal_G1_passed") is False and value.get("training_authority") is False,
         "COMPLETE_CUSTODIAN_OPEN_PROGRAM_COMPARISON")
    exact = {"planned_calibration_rows": 72, "planned_blind_rows": 144,
             "calibration_parents": 6, "blind_parents": 12, "calibration_open_rows": 12, "blind_open_rows": 24,
             "open_conditions": 2, "shared_engine_count": 1, "same_engine_condition_pairs": 2,
             "same_engine_condition_row_pairs": 36, "calibration_native_program_groups": 4,
             "blind_native_program_groups": 4, "same_engine_condition_id_overlap": 0,
             "same_engine_condition_token_overlap": 0, "cross_open_condition_id_overlap": 0,
             "cross_open_condition_token_overlap": 0, "source_calls": 0, "model_calls": 0,
             "audio_reads": 0, "G5_identity_or_script_parses": 0, "raw_model_result_reads": 0}
    for name, expected in exact.items():
        need(type(value.get(name)) is int and value[name] == expected, "EXACT_OPEN_PROGRAM_COUNT:" + name)
    for role, field in ((CAL, "calibration_design"), (BLIND, "new_blind_design")):
        design = study / role / "design.json"
        need(value[field]["sha256"] == DESIGN_SHA256[role] == sha(design)
             and value[field]["bytes"] == design.stat().st_size, "OPEN_PROGRAM_LOCAL_DESIGN_BYTES")
    return value


def table(rows, key="id"):
    need(isinstance(rows, list) and all(isinstance(row, dict) for row in rows), "ROW_LIST")
    result = {row[key]: row for row in rows}
    need(len(result) == len(rows), "DUPLICATE_ROW")
    return result


def fixed_prediction(raw, margin):
    need(raw in (*NAMES, "OTHER") and type(margin) in (int, float) and math.isfinite(margin),
         "FINITE_FROZEN_READOUT")
    return raw if raw in CUTS and margin > CUTS[raw] else "OTHER"


def check_runtime(observed, expected, message="ACTUAL_ENCODER_RUNTIME"):
    need(isinstance(observed, dict) and observed == expected
         and type(observed.get("torch_intraop_threads")) is int
         and type(observed.get("torch_interop_threads")) is int, message)
    return observed


def runtime_spec(p, kind):
    runtime = p.get("encoder_runtime")
    need(isinstance(runtime, dict) and set(runtime) == set(ENCODER_RUNTIME),
         "REGISTERED_ENCODER_RUNTIME_ROSTER")
    for stage, expected in ENCODER_RUNTIME.items():
        check_runtime(runtime[stage], expected, "REGISTERED_ENCODER_RUNTIME:" + stage)
    need(kind in runtime, "ENCODER_RUNTIME_STAGE")
    return runtime[kind]


def observed_runtime(torch):
    """Read effective settings; requested setter values are never evidence."""
    return {"torch_intraop_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "blas_environment": {name: os.environ.get(name) for name in BLAS_ENVIRONMENT}}


def encoder_runtime_receipt(folder, kind, p, registration_sha, protocol_sha):
    folder = Path(folder)
    expected = runtime_spec(p, kind)
    reg = read(folder / "registration.json")
    loaded = read(folder / "model-loaded.json")
    done = read(folder / "completed.json")
    loaded_sha = sha(folder / "model-loaded.json")
    check_runtime(reg.get("encoder_runtime"), expected, "REGISTERED_STAGE_RUNTIME")
    need(loaded.get("schema") == "kws-r40-encoder-runtime-v1" and loaded.get("stage") == kind
         and loaded.get("protocol_sha256") == protocol_sha
         and loaded.get("source_registration_sha256") == registration_sha
         and loaded.get("runner_sha256") == p["verification_files"]["run_stage.py"]
         and type(loaded.get("neural_audio_entries")) is int and loaded["neural_audio_entries"] == 0
         and loaded.get("runtime_observed_after_model_load") is True,
         "BOUND_PRE_FORWARD_RUNTIME_RECEIPT")
    check_runtime(loaded.get("requested_runtime"), expected, "REQUESTED_ENCODER_RUNTIME")
    check_runtime(loaded.get("observed_runtime"), expected)
    check_runtime(done.get("observed_runtime"), expected)
    need(done.get("model_loaded_sha256") == loaded_sha, "SEALED_ENCODER_RUNTIME_RECEIPT")
    return loaded_sha


def supervised_stage(folder, p, registration_sha, protocol_sha):
    """Read the bounded parent and child receipts as one inseparable stage."""
    folder = Path(folder)
    parent = folder.with_name(folder.name + ".supervisor")
    need(not (parent / "FAILED.json").exists(), "NO_FAILED_STAGE_SUPERVISOR")
    start, done = read(parent / "STARTED.json"), read(parent / "COMPLETED.json")
    reg, returned = read(folder / "registration.json"), read(folder / "completed.json")
    need(start.get("schema") == STAGE_SUPERVISION["schema"]
         and start.get("study_id") == STUDY_ID and start.get("stage") == folder.name
         and start.get("role") in ROLES and start.get("planned_rows") == ROLES[start["role"]]
         and start.get("protocol_sha256") == protocol_sha
         and start.get("source_registration_sha256") == registration_sha
         and start.get("runner_sha256") == p["verification_files"]["run_stage.py"]
         and start.get("runtime_preflight_sha256") == p["runtime_preflight_sha256"]
         and start.get("timeout_seconds") == TIMEOUTS["encoder_stage"]
         and start.get("cleanup_grace_seconds") == TIMEOUTS["cancellation_grace"]["stage_child"]
         and start.get("attempt") == 1 and start.get("automatic_retry") is False
         and start.get("parent_model_calls") == 0
         and start.get("output") == str(folder.absolute())
         and reg.get("supervisor_started_sha256") == sha(parent / "STARTED.json")
         and reg.get("runtime_preflight_sha256") == p["runtime_preflight_sha256"],
         "BOUND_STAGE_SUPERVISOR_START")
    need(done.get("schema") == "kws-r40-r35-stage-supervision-completion-v1"
         and done.get("started_sha256") == sha(parent / "STARTED.json")
         and type(done.get("child_exit_code")) is int and done["child_exit_code"] == 0
         and done.get("child_processes") == 1 and done.get("retry_attempts") == 0
         and done.get("child_registration_sha256") == sha(folder / "registration.json")
         and done.get("child_completed_sha256") == sha(folder / "completed.json")
         and type(done.get("elapsed_seconds")) in (int, float) and math.isfinite(done["elapsed_seconds"])
         and 0 <= done["elapsed_seconds"] <= TIMEOUTS["encoder_stage"]
         and returned.get("stage") == folder.name
         and returned.get("attempted") == returned.get("returned") == returned.get("completed") == start["planned_rows"]
         and reg.get("role") == start["role"]
         and reg.get("protocol_sha256") == protocol_sha
         and reg.get("source_registration_sha256") == registration_sha
         and reg.get("manifest_sha256") == returned.get("manifest_sha256") == start["manifest_sha256"],
         "COMPLETE_BOUNDED_STAGE_CHILD")
    for label in ("stdout", "stderr"):
        path = parent / (label + ".log")
        need(done[label] == {"sha256": sha(path), "bytes": path.stat().st_size},
             "STAGE_SUPERVISOR_LOG_BYTES")
    return sha(parent / "COMPLETED.json")


def frozen(candidate):
    candidate = Path(candidate)
    need(sha(candidate / "target_calibration/freeze.json") == FREEZE, "UNCHANGED_R35_FREEZE")
    original = read(candidate / "target_calibration/freeze.json")
    need(original["model_sha256"] == READOUT and original["cutoffs"] == list(CUTS.values()),
         "UNCHANGED_R35_WEIGHTS_AND_CUTS")
    need(len(original["sha256"]) == 11, "ORIGINAL_R35_COMPONENT_ROSTER")
    for name, pin in original["sha256"].items():
        need(not Path(name).is_absolute() and ".." not in Path(name).parts
             and sha(candidate / name) == pin, "UNCHANGED_R35_COMPONENT:" + name)
    model = read(candidate / "MODEL.json")
    expected_files = dict(original["sha256"], **{"target_calibration/freeze.json": FREEZE})
    need(model == {"schema": "kws-r35-frozen-candidate-v1", "files": expected_files,
                   "upstream_freeze_sha256": FREEZE, "readout_sha256": READOUT,
                   "cutoffs": CUTS, "threshold_refit_allowed": False,
                   "formal_gate_authority": False, "training_authority": False},
         "EXACT_FROZEN_R35_CANDIDATE")
    return model


def protocol(path, expected, candidate=None):
    need(HEX64.fullmatch(expected) and sha(path) == expected, "FROZEN_FORMAL_PROTOCOL")
    value = read(path)
    need(value.get("schema") == "kws-r35-prospective-g1-v1"
         and value.get("study_id") == STUDY_ID
         and value.get("upstream_r35_freeze_sha256") == FREEZE
         and value.get("readout_sha256") == READOUT and value.get("fixed_cutoffs") == CUTS
         and value.get("role_sizes") == ROLES
         and value.get("calibration_rule") == {"fit_thresholds": False,
              "wrong_named_acceptances_max": 0, "own_support_per_engine_min": 1}
         and value.get("blind_rule") == {"own_support_per_name_min": 10,
              "own_support_per_name_per_engine_min": 4, "target_false_acceptances_max": 0,
              "target_non_target_denominator": 132}
         and value.get("observation_policy") == {
             "all_four_original_returns_required": True,
             "missing_or_failed_return": "incomplete_batch_no_admission",
             "empty_asr_return": "retain_verbatim_diagnostic_keep_planned_row",
             "asr_consensus_is_truth": False,
             "decision_function": "unchanged_frozen_R35_acoustic_readout"}
         and value.get("held_blind_engine_required") is True
         and value.get("training_authority") is False
         and value.get("worker_archive_sha256") == WORKER_ARCHIVE,
         "UNCHANGED_G1_GATES_AND_FIXED_R35_CUTS")
    need(value.get("history_sha256") == HISTORY_SHA256 and value.get("history_count") == HISTORY_COUNT,
         "COMPLETE_POST_TERMINATOR_SOURCE_HISTORY")
    need(value.get("source_policy_sha256") == SOURCE_POLICY_SHA256
         and value.get("request_policy_sha256") == REQUEST_POLICY_SHA256
         and value.get("reserved_blind_design_sha256") == RESERVED_BLIND_DESIGN_SHA256
         and value.get("design_sha256") == DESIGN_SHA256
         and value.get("blind_custody_sha256") == BLIND_CUSTODY_SHA256
         and value.get("open_program_independence_sha256") == OPEN_PROGRAM_INDEPENDENCE_SHA256
         and value.get("execution_budget") == EXECUTION_BUDGET
         and value.get("timeouts_seconds") == TIMEOUTS
         and value.get("stage_supervision") == STAGE_SUPERVISION
         and value.get("blind_design_access") == BLIND_ACCESS,
         "R40_EXACT_NATIVE_POLICY_AND_PROSPECTIVE_BUDGET")
    check_preflight(value.get("runtime_preflight"))
    need(HEX64.fullmatch(value.get("runtime_preflight_sha256", "")), "REGISTERED_PREFLIGHT_BYTES")
    for kind in ENCODER_RUNTIME:
        runtime_spec(value, kind)
    files = value.get("verification_files", {})
    need(set(files) == {"common.py", "run_stage.py", "verify_g1.py", "intake_g1.py"},
         "EXACT_FORMAL_EXECUTABLE_ROSTER")
    for name, pin in files.items():
        need(sha(HERE / name) == pin, "REGISTERED_FORMAL_EXECUTABLE:" + name)
    need(set(value["native_initialization_sha256"]) == set(PROVIDERS)
         and set(value["identities"]) == set(PROVIDERS)
         and len(value["worker_files"]) == 12, "ORIGINAL_FOUR_OBSERVERS")
    observer_contract = {name: value[name] for name in
                         ("identities", "native_initialization_sha256", "worker_files")}
    need(value.get("upstream_observer_protocol_sha256") == OBSERVER_PROTOCOL
         and hashlib.sha256(json.dumps(observer_contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
         == OBSERVER_CONTRACT, "UNCHANGED_OBSERVER_CONTRACT")
    if candidate is not None:
        frozen(candidate)
        need(sha(Path(candidate) / "MODEL.json") == value["candidate_model_sha256"],
             "REGISTERED_CANDIDATE_IDENTITY")
    return value


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def revision(ref):
    rev, sep, name = ref.partition(":")
    need(sep and re.fullmatch(r"[a-f0-9]{40}", rev) and name and not name.startswith("/")
         and ".." not in name.split("/") and not any(c.isspace() for c in name), "FIXED_PUBLIC_REF")
    return rev


def public(repo, ref):
    rev = revision(ref)
    url = git(repo, "remote", "get-url", "origin").decode().strip()
    need(url in ("https://github.com/jiying2007/kws-data", "https://github.com/jiying2007/kws-data.git",
                 "git@github.com:jiying2007/kws-data.git") or re.fullmatch(
                 r"https://git\.chatgpt-team\.site/(?:[^/?#]+/)*jiying2007/kws-data(?:\.git)?", url),
         "EXPECTED_PUBLIC_DATA_ORIGIN")
    git(repo, "merge-base", "--is-ancestor", rev, "refs/remotes/origin/main")
    return json.loads(git(repo, "show", ref), object_pairs_hook=pairs)


def before(repo, earlier, later):
    left, right = revision(earlier), revision(later)
    need(left != right, "DISTINCT_PROTECTED_COMMITMENTS")
    git(repo, "merge-base", "--is-ancestor", left, right)


def bounded_process(command, *, stdout, stderr, timeout, env=None, grace=1):
    """End the complete child process group on timeout or parent cancellation."""
    process = None
    old_handler = signal.getsignal(signal.SIGTERM)

    def interrupted(_signum, _frame):
        raise InterruptedError("FORMAL_PARENT_CANCELLED")

    def kill_group(sig):
        if process is not None:
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass

    signal.signal(signal.SIGTERM, interrupted)
    try:
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=env, start_new_session=True)
        code = process.wait(timeout=timeout)
        if code != 0:
            raise subprocess.CalledProcessError(code, command)
    except BaseException:
        kill_group(signal.SIGTERM)
        if process is not None:
            try:
                process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                pass
        kill_group(signal.SIGKILL)
        if process is not None:
            process.wait(timeout=3)
        raise
    finally:
        # A successful registered stage also cannot leave a detached worker in
        # its own process group. Nested verifier cancellation is handled above.
        kill_group(signal.SIGKILL)
        signal.signal(signal.SIGTERM, old_handler)


def completed_source(stage):
    stage = Path(stage)
    need(stage.name in ROLES and not any((stage / name).exists() for name in
         ("SOURCE_FAILED.json", "SOURCE_SUPERVISOR_FAILED.json")), "NO_FAILED_SOURCE_ROLE")
    start = read(stage / "SOURCE_SUPERVISOR_STARTED.json")
    done = read(stage / "SOURCE_SUPERVISOR_COMPLETED.json")
    child = read(stage / "SOURCE_COMPLETED.json")
    size = ROLES[stage.name]
    supervisor = stage.parent / "run_source.py"
    assets = read(stage.parent / "source/source-plan.json")["assets"]
    pins = [entry for entry in assets if Path(entry["path"]) == supervisor.absolute()]
    need(len(pins) == 1 and sha(supervisor) == pins[0]["sha256"] == start["supervisor_code_sha256"],
         "REGISTERED_SOURCE_SUPERVISOR")
    need(start.get("schema") == "kws-r40-source-supervisor-v1" and start.get("study_id") == STUDY_ID
         and start.get("role") == stage.name and start.get("planned_rows") == size
         and start.get("first_attempt_only") is True
         and start.get("init_timeout_seconds") == TIMEOUTS["source"]["initialization"]
         and start.get("per_row_timeout_seconds") == TIMEOUTS["source"]["row"]
         and start.get("role_timeout_seconds") == TIMEOUTS["source"]["role"]
         and start.get("registration_sha256") == sha(stage.parent / "registration.json"),
         "BOUND_SOURCE_PARENT_START")
    need(done.get("schema") == "kws-r40-source-supervisor-completion-v1"
         and done.get("role") == stage.name and done.get("planned_rows") == size
         and done.get("child_exit_code") == 0 and done.get("retry_attempts") == 0
         and done.get("supervisor_receipt_sha256") == sha(stage / "SOURCE_SUPERVISOR_STARTED.json")
         and done.get("source_completion_sha256") == sha(stage / "SOURCE_COMPLETED.json")
         and type(done.get("elapsed_seconds")) in (int, float) and math.isfinite(done["elapsed_seconds"])
         and 0 <= done["elapsed_seconds"] <= TIMEOUTS["source"]["role"]
         and child.get("role") == stage.name and child.get("rows") == child.get("native_first_returns") == size
         and child.get("started_sha256") == sha(stage / "SOURCE_STARTED.json"), "COMPLETE_BOUNDED_SOURCE_ROLE")
    for field, filename in (("private_stdout", "source.private.stdout.log"), ("private_stderr", "source.private.stderr.log")):
        need(sha(stage / filename) == done[field]["sha256"]
             and (stage / filename).stat().st_size == done[field]["bytes"], "SOURCE_PARENT_PRIVATE_LOG_BYTES")
    return {"source_completion_sha256": sha(stage / "SOURCE_COMPLETED.json"),
            "supervisor_completion_sha256": sha(stage / "SOURCE_SUPERVISOR_COMPLETED.json")}


def registration_commitment(study, protocol_value):
    reg = read(Path(study) / "registration.json")
    return {"schema": "kws-r35-formal-registration-commitment-v1",
            "study_id": STUDY_ID,
            "registration_sha256": sha(Path(study) / "registration.json"),
            "protocol_sha256": reg["protocol_sha256"],
            "candidate_model_sha256": protocol_value["candidate_model_sha256"],
            "history_sha256": reg["history_file_sha256"],
            "design_sha256": {role: reg["preregistered"][role]["design_sha256"] for role in ROLES},
            "training_authority": False}


def check_registration(study, protocol_path, protocol_sha, repo, registration_ref, calibration_ref=None):
    study = Path(study)
    p = protocol(protocol_path, protocol_sha)
    need(not any((study / name).exists() for name in ("EXECUTION_STOP.json", "STOP.json")),
         "R40_TERMINAL_STUDY")
    check_preflight_file(study, p)
    reg = read(study / "registration.json")
    need(reg.get("schema") == "kws-r35-formal-registration-v1"
         and reg.get("study_id") == STUDY_ID
         and reg.get("protocol_sha256") == protocol_sha
         and reg.get("candidate_model_sha256") == p["candidate_model_sha256"]
         and reg.get("source_implementation_sha256") == p["source_implementation_sha256"]
         and reg.get("observer_implementation_sha256") == p["observer_implementation_sha256"]
         and reg.get("training_authority") is False
         and reg.get("source_parents") == p["source_parents"], "PRIVATE_FORMAL_REGISTRATION")
    need(reg.get("source_plan_file") == "source/source-plan.json"
         and sha(study / reg["source_plan_file"]) == reg["source_plan_sha256"] == p["source_plan_sha256"],
         "FROZEN_SOURCE_PLAN")
    source_plan = read(study / reg["source_plan_file"])
    need(source_plan.get("execution_budget") == EXECUTION_BUDGET
         and source_plan.get("timeouts_seconds") == TIMEOUTS
         and source_plan.get("stage_supervision") == STAGE_SUPERVISION
         and sha(study / "source/policy.py") == p["source_policy_sha256"]
         and sha(study / "source/request_policy.py") == p["request_policy_sha256"],
         "SOURCE_POLICY_AND_EXECUTION_CONTRACT_JOIN")
    check_blind_custody(study, reg["preregistered"])
    check_open_program_independence(study)
    history = read(study / "history.json")
    need(sha(study / "history.json") == reg["history_file_sha256"] == p["history_sha256"]
         and isinstance(history, list) and len(history) == len(set(history))
         and all(isinstance(item, str) and HEX64.fullmatch(item) for item in history), "FROZEN_PCM_HISTORY")
    need(public(repo, registration_ref) == registration_commitment(study, p), "PUBLIC_PREAUDIO_COMMITMENT")
    if calibration_ref is not None:
        # A hash/name alone is not permission to inspect the retained blind
        # design. Verify the ordered, actual passing CAL commitment first.
        check_calibration_commitment(study, repo, calibration_ref, registration_ref, p)
    seen_ids, seen_seeds, seen_people = set(), set(), set()
    designs, engines = {}, {}
    need(set(reg["preregistered"]) == set(ROLES), "BOTH_ROLES_PREDECLARED")
    for role, size in ROLES.items():
        path = study / role / "design.json"
        entry = reg["preregistered"][role]
        need(sha(path) == entry["design_sha256"] and entry["planned"] == size,
             "FROZEN_COMPLETE_ROLE_DESIGN")
        parents = table([v for v in reg["source_parents"] if v["role"] == role], "parent_id")
        need(len(parents) == size // 12 and not set(parents) & seen_people, "DISJOINT_WHOLE_SPEAKERS")
        seen_people.update(parents)
        engine_counts = Counter(v["engine"] for v in parents.values())
        need(len(engine_counts) == 2 and set(engine_counts.values()) == {size // 24}, "BALANCED_TWO_ENGINES")
        engines[role] = set(engine_counts)
        if role == BLIND and calibration_ref is None:
            # The separately bound custodian checks the complete blind envelope
            # and its ID/seed exclusions. No protected row is parsed in CAL.
            designs[role] = None
            continue
        d = read(path); rows = table(d["rows"])
        need(d["role"] == role and d["batch_id"] == entry["batch_id"] and len(rows) == size,
             "FROZEN_COMPLETE_ROLE_DESIGN")
        need(not set(rows) & seen_ids and len({r["seed"] for r in rows.values()}) == size
             and not {r["seed"] for r in rows.values()} & seen_seeds, "DISJOINT_IDS_AND_SEEDS")
        seen_ids.update(rows); seen_seeds.update(r["seed"] for r in rows.values())
        for row in rows.values():
            need(HEX32.fullmatch(row["id"]) and row["parent_id"] == row["voice_family"]
                 and row["parent_id"] in parents and row["engine"] == parents[row["parent_id"]]["engine"]
                 and type(row["seed"]) is int and 0 <= row["seed"] < 2 ** 32, "ENROLLED_SOURCE_IDENTITY")
        for person in parents:
            need(Counter(r["condition_id"] for r in rows.values() if r["parent_id"] == person)
                 == dict.fromkeys(NAMES + OPEN, 1), "TWELVE_WHOLE_PARENT_CONDITIONS")
        designs[role] = d
    need(engines[BLIND] - engines[CAL], "WHOLLY_HELD_BLIND_ENGINE")
    return reg, designs, set(history), p


def calibration_commitment(study, registration_ref):
    folder = Path(study) / CAL / "assessment"
    return {"schema": "kws-r35-fixed-calibration-commitment-v1",
            "study_id": STUDY_ID,
            "registration_ref": registration_ref,
            "registration_sha256": sha(Path(study) / "registration.json"),
            "threshold_lock_file_sha256": sha(folder / "THRESHOLDS.json"),
            "calibration_file_sha256": sha(folder / "CALIBRATION.json"),
            "calibration": read(folder / "CALIBRATION.json"), "training_authority": False}


def check_calibration_commitment(study, repo, calibration_ref, registration_ref, protocol_value):
    before(repo, registration_ref, calibration_ref)
    expected = calibration_commitment(study, registration_ref)
    need(public(repo, calibration_ref) == expected, "PUBLIC_CALIBRATION_COMMITMENT")
    completed_source(Path(study) / CAL)
    lock = read(Path(study) / CAL / "assessment/THRESHOLDS.json")
    calibration = expected["calibration"]
    counts = calibration["counts"]
    own, engines = counts["own_supported"], counts["by_engine"]
    need(calibration.get("schema") == "kws-r35-prospective-g1-result-v1"
         and calibration.get("study_id") == STUDY_ID and calibration.get("role") == CAL
         and calibration.get("planned_rows") == 72 and calibration.get("receipt_count") == 288
         and calibration.get("threshold_fit_performed") is False
         and calibration.get("training_authority") is False
         and counts["wrong_named_acceptances"] == 0 and counts["target_false_accepts"] == {"MERO": 0, "VOSEN": 0}
         and set(own) == set(NAMES) and len(engines) == 2
         and all(set(values) == set(NAMES) for values in engines.values()), "COMPLETE_ZERO_ERROR_CALIBRATION")
    for name in NAMES:
        pieces = [values[name] for values in engines.values()]
        need(type(own[name]) is int and all(type(value) is int and 0 <= value <= 3 for value in pieces)
             and own[name] == sum(pieces), "CALIBRATION_SUPPORT_COUNTS")
    support = {name: sum(values.values()) for name, values in engines.items()}
    need(counts["engine_support"] == support and min(support.values()) > 0
         and sum(calibration["decisions"].values()) == 72, "BOTH_CALIBRATION_ENGINES_SUPPORTED")
    need(expected["calibration"]["passed"] is True and lock.get("schema") == "kws-r35-fixed-calibration-v1"
         and lock.get("study_id") == STUDY_ID and lock.get("training_authority") is False
         and lock.get("thresholds") == CUTS and lock.get("threshold_fit_performed") is False
         and lock.get("scorer") == protocol_value["candidate_model_sha256"]
         and lock.get("protocol_sha256") == calibration.get("protocol_sha256") == sha(Path(study) / "protocol.json")
         and lock.get("upstream_r35_freeze_sha256") == FREEZE
         and lock.get("source_registration_sha256") == expected["registration_sha256"]
         and lock.get("calibration_file_sha256") == expected["calibration_file_sha256"],
         "PASSING_FIXED_CUT_CALIBRATION")
    return lock


def manifest(path, expected, size):
    need(sha(path) == expected, "ANONYMOUS_MANIFEST_SHA")
    obj = read(path); rows = table(obj["rows"])
    need(type(obj.get("schema")) is int and obj["schema"] == 1 and obj.get("sample_rate") == 16000 and len(rows) == size
         and len({r["pcm_sha256"] for r in rows.values()}) == size, "COMPLETE_UNIQUE_PCM")
    need({p.name for p in Path(path).parent.iterdir()} == {"manifest.json", *(i + ".wav" for i in rows)},
         "ANONYMOUS_WAV_ONLY_DIRECTORY")
    for ident, row in rows.items():
        need(set(row) == {"id", "samples", "wav_sha256", "pcm_sha256"} and HEX32.fullmatch(ident)
             and type(row["samples"]) is int and 2320 <= row["samples"] <= 160000, "ANONYMOUS_ROW_GEOMETRY")
        wav = Path(path).parent / (ident + ".wav")
        need(sha(wav) == row["wav_sha256"], "WAV_BYTES")
        with wave.open(str(wav)) as stream:
            need(stream.getparams()[:4] == (1, 2, 16000, row["samples"]), "WAV_FORMAT")
            pcm = stream.readframes(row["samples"])
        need(hashlib.sha256(pcm).hexdigest() == row["pcm_sha256"], "PCM_BYTES")
    return list(rows.values())
