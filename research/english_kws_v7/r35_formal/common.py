"""Exact identities and pre-audio commitments for one prospective frozen-R35 G1.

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
import wave

HERE = Path(__file__).resolve().parent
STUDY_ID = "r37-g1-fixed-r35-threadmatched-20261204"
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
HISTORY_SHA256 = "b4850c3e48a44638d26f592f0c9e9c7e595f457d524e946fd6bc82a50f8826a9"
HISTORY_COUNT = 13828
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
    need(loaded.get("schema") == "kws-r37-encoder-runtime-v1" and loaded.get("stage") == kind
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
         "COMPLETE_POST_R36_SOURCE_HISTORY")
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
    need(start.get("schema") == "kws-r37-source-supervisor-v1" and start.get("study_id") == STUDY_ID
         and start.get("role") == stage.name and start.get("planned_rows") == size
         and start.get("first_attempt_only") is True and start.get("role_timeout_seconds") == 1800
         and start.get("registration_sha256") == sha(stage.parent / "registration.json"),
         "BOUND_SOURCE_PARENT_START")
    need(done.get("schema") == "kws-r37-source-supervisor-completion-v1"
         and done.get("role") == stage.name and done.get("planned_rows") == size
         and done.get("child_exit_code") == 0 and done.get("retry_attempts") == 0
         and done.get("supervisor_receipt_sha256") == sha(stage / "SOURCE_SUPERVISOR_STARTED.json")
         and done.get("source_completion_sha256") == sha(stage / "SOURCE_COMPLETED.json")
         and type(done.get("elapsed_seconds")) in (int, float) and math.isfinite(done["elapsed_seconds"])
         and 0 <= done["elapsed_seconds"] <= 1800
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


def check_registration(study, protocol_path, protocol_sha, repo, registration_ref):
    study = Path(study)
    p = protocol(protocol_path, protocol_sha)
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
    history = read(study / "history.json")
    need(sha(study / "history.json") == reg["history_file_sha256"] == p["history_sha256"]
         and isinstance(history, list) and len(history) == len(set(history))
         and all(isinstance(item, str) and HEX64.fullmatch(item) for item in history), "FROZEN_PCM_HISTORY")
    need(public(repo, registration_ref) == registration_commitment(study, p), "PUBLIC_PREAUDIO_COMMITMENT")
    seen_ids, seen_seeds, seen_people = set(), set(), set()
    designs, engines = {}, {}
    need(set(reg["preregistered"]) == set(ROLES), "BOTH_ROLES_PREDECLARED")
    for role, size in ROLES.items():
        path = study / role / "design.json"
        d = read(path); rows = table(d["rows"]); entry = reg["preregistered"][role]
        need(sha(path) == entry["design_sha256"] and d["role"] == role
             and d["batch_id"] == entry["batch_id"] and entry["planned"] == len(rows) == size,
             "FROZEN_COMPLETE_ROLE_DESIGN")
        parents = table([v for v in reg["source_parents"] if v["role"] == role], "parent_id")
        need(len(parents) == size // 12 and not set(parents) & seen_people, "DISJOINT_WHOLE_SPEAKERS")
        seen_people.update(parents)
        engine_counts = Counter(v["engine"] for v in parents.values())
        need(len(engine_counts) == 2 and set(engine_counts.values()) == {size // 24}, "BALANCED_TWO_ENGINES")
        engines[role] = set(engine_counts)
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
