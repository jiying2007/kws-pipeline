"""Read the exact prospective R35 entry without promoting a failed experiment.

This consumer recomputes the blind verdict from sealed anonymous predictions
and verifies the three ordered public commitments. It does not call a model,
generate audio, change thresholds, or enable the older R13/R17 G2 scorer. The
admit command invokes the pinned cold intake once and keeps its failed attempt.
"""
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

SOURCE_PROTOCOL = "949cf70e9d2ff67de74258bda934eb9f1c404915b2fa9059b65e156b5d93a6dd"
R37_PROTOCOL = "4e3568277d0c027291f66a25e59bb83e12e102c004fcfb7e9baa9f2bfecb8830"
R40_PROTOCOL = "a1de1bd8bf6625074caf767518e6c8c49cdd920ce0c227746c21568de8b1fcd9"
R35_MODEL = "99dc95eb05a36dcfabbaa005e33a6d5180cb391a38699ee724f5fe9c6e6d7c39"
FREEZE = "4d726f47644ea36e86e4cd6f38b408121c923717e3713942eca7579ff888f008"
READOUT = "8234b75c1ac3dbc7f4b70fbcb9690eacccb6b00790cd0564fa84ee267b78a146"
NAMES = ("MERO", "MIRO", "NERO", "MEMO", "VOSEN", "BOSEN_S", "VOZEN", "BOSEN_Z")
OPEN = ("HEY", "PARTIAL", "OPEN_HEY", "OPEN_PLAIN")
CUTS = dict(zip(NAMES, (.15, 0., 0., 0., .15, 0., 0., 0.)))
PROVIDERS = ("qwen", "whisper", "parakeet", "phoneme")
FILES = ("ADMISSION.json", "GATE.json", "THRESHOLDS.json", "CALIBRATION.json",
         "ANONYMOUS.json", "DESIGN.json", "REGISTRATION.json", "MANIFEST.json",
         "PROTOCOL.json", "MODEL.json")
# Protocol pins identify reviewed bytes, not a passing scientific outcome.
ROUNDS = {R37_PROTOCOL: {
    "study_id": "r37-g1-fixed-r35-threadmatched-20261204",
    "model_sha256": R35_MODEL,
    "verification_files": {
        "common.py": "99f017345b103826138a681da0c7494697dce4bf3075901569e44c0caa481272",
        "run_stage.py": "54b28f38982b16b80237e6fe7cbaf586852ef58b9c441cf2b1babd9417f444a9",
        "verify_g1.py": "527d9adfa09d4131dde93d92d1530e5dae04e35a9144a0c25fe8334f1b43d736",
        "intake_g1.py": "5dd853db4b5c708c4edf21196dae7cffc6500a9a987ccd5073018aca6e2e4fb4"}},
    R40_PROTOCOL: {
        "study_id": "r40-g1-fixed-r35-phoneme-terminator-20261204",
        "model_sha256": R35_MODEL, "intake_cleanup_grace_seconds": 13,
        "verification_files": {
            "common.py": "de111e942fbbe137b90b18a367ac62003f1b1a300677c946940181d2b2412caa",
            "run_stage.py": "87bcf8b9197172636853ae1481ef069e15d2954a6f93309644b9db6f4edf9aea",
            "verify_g1.py": "29f2a8e55d710d37aad5fa2240cf3c54ebd217e528c8d5238fc4bc1c2867800d",
            "intake_g1.py": "e444e76df36478bf54cf83ad42f41fd65aa8e81a53925dd12be79ccfd076ba66"}}}
# Local validator paths are code, never selected by a protocol document. Each
# module is checked against its exact registered common.py before it is loaded.
ROUND_VALIDATORS = {R37_PROTOCOL: "r35_formal/common.py", R40_PROTOCOL: "r40_formal/common.py"}
RUNTIME_IMPORTS = {"verifier": ("numpy", "scipy.signal"), "encoder": ("numpy", "torch", "transformers")}
PREFLIGHT = """
import hashlib, importlib, importlib.metadata, json, pathlib, sys
role, names = sys.argv[1], sys.argv[2:]
for name in names:
    importlib.import_module(name)
print(json.dumps({"schema":"kws-r35-runtime-import-preflight-v1", "role":role,
    "executable":sys.executable, "executable_sha256":hashlib.sha256(pathlib.Path(sys.executable).resolve().read_bytes()).hexdigest(),
    "imports":names, "versions":{name:importlib.metadata.version(name.split('.')[0]) for name in names},
    "model_calls":0}, sort_keys=True))
"""


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def is_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) and value != "0" * 64


def integer(value, lo, hi):
    return type(value) is int and lo <= value <= hi


def pairs(items):
    result = {}
    for key, value in items:
        need(key not in result, "R35_DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("R35_NONFINITE_JSON")))


def raw(path):
    path = Path(path)
    need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), "R35_REGULAR_FILE")
    return path.read_bytes()


def read(path):
    return decode(raw(path))


def sha(path):
    return digest(raw(path))


def write(path, value):
    path = Path(path)
    need(not os.path.lexists(path) and not any(p.is_symlink() for p in path.parents), "R35_NEW_OUTPUT")
    with path.open("xb") as stream:
        os.chmod(path, 0o600)
        stream.write((json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())


def rows(value, size, reason):
    need(isinstance(value, list) and len(value) == size
         and all(isinstance(row, dict) and re.fullmatch(r"[a-f0-9]{32}", row.get("id", "")) for row in value), reason)
    result = {row["id"]: row for row in value}
    need(len(result) == size, reason)
    return result


def round_identity(protocol_pin, protocol, model_pin):
    need(protocol_pin in ROUNDS, "R35_UNREGISTERED_PROTOCOL")
    expected = ROUNDS[protocol_pin]
    need(protocol.get("schema") == "kws-r35-prospective-g1-v1"
         and protocol.get("study_id") == expected["study_id"]
         and protocol.get("candidate_model_sha256") == model_pin == expected["model_sha256"]
         and protocol.get("verification_files") == expected["verification_files"]
         and protocol.get("upstream_r35_freeze_sha256") == FREEZE
         and protocol.get("readout_sha256") == READOUT and protocol.get("fixed_cutoffs") == CUTS
         and protocol.get("training_authority") is False, "R35_EXACT_PROTOCOL_AND_CANDIDATE")
    return expected


def registered_protocol(path, protocol_pin, candidate=None):
    """Dispatch reviewed round bytes without interpreting R40 as historical R37."""
    need(protocol_pin in ROUNDS and protocol_pin in ROUND_VALIDATORS,
         "R35_REGISTERED_ROUND_VALIDATOR")
    need(sha(path) == protocol_pin, "R35_REGISTERED_PROTOCOL_BYTES")
    value = read(path)
    model_pin = sha(Path(candidate) / "MODEL.json") if candidate is not None else value.get("candidate_model_sha256")
    trust = round_identity(protocol_pin, value, model_pin)
    validator = Path(__file__).resolve().parent / ROUND_VALIDATORS[protocol_pin]
    need(sha(validator) == trust["verification_files"]["common.py"],
         "R35_PINNED_ROUND_VALIDATOR")
    spec = importlib.util.spec_from_file_location("registered_r35_round_" + protocol_pin, validator)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.protocol(path, protocol_pin, candidate)


def verdict(gate, role, study_id):
    size, per_engine = (72, 3) if role == "scorer_calibration" else (144, 6)
    need(role in ("scorer_calibration", "scorer_blind")
         and gate.get("schema") == "kws-r35-prospective-g1-result-v1"
         and gate.get("study_id") == study_id and gate.get("role") == role
         and gate.get("passed") is True and integer(gate.get("planned_rows"), size, size)
         and integer(gate.get("receipt_count"), 4 * size, 4 * size)
         and gate.get("training_authority") is False and gate.get("threshold_fit_performed") is False,
         "R35_ORIGINAL_PASS_REQUIRED")
    counts = gate["counts"]
    own, engines, false = counts["own_supported"], counts["by_engine"], counts["target_false_accepts"]
    need(set(counts) == {"own_supported", "by_engine", "target_false_accepts", "wrong_named_acceptances", "engine_support"}
         and set(own) == set(NAMES) and len(engines) == 2
         and all(set(values) == set(NAMES) for values in engines.values())
         and set(false) == {"MERO", "VOSEN"} and all(integer(v, 0, 0) for v in false.values())
         and integer(counts["wrong_named_acceptances"], 0, size), "R35_ORIGINAL_COUNT_ROSTER")
    for name in NAMES:
        pieces = [values[name] for values in engines.values()]
        need(integer(own[name], 0 if size == 72 else 10, 2 * per_engine)
             and all(integer(v, 0 if size == 72 else 4, per_engine) for v in pieces)
             and sum(pieces) == own[name], "R35_CLASS_AND_ENGINE_SUPPORT")
    support = {engine: sum(values.values()) for engine, values in engines.items()}
    need(counts["engine_support"] == support
         and all(integer(v, 1, size // 2) for v in counts["engine_support"].values()),
         "R35_ENGINE_SUPPORT")
    decisions = gate["decisions"]
    need(set(decisions) <= set(NAMES) | {"OTHER"}
         and all(integer(v, 0, size) for v in decisions.values()) and sum(decisions.values()) == size
         and all(decisions.get(name, 0) >= own[name] for name in NAMES)
         and all(decisions.get(name, 0) == own[name] for name in false)
         and gate.get("target_non_target_denominator") == {"MERO": size - 2 * per_engine, "VOSEN": size - 2 * per_engine},
         "R35_FULL_DENOMINATOR")
    if size == 72:
        need(integer(counts["wrong_named_acceptances"], 0, 0)
             and all(decisions.get(name, 0) == own[name] for name in NAMES), "R35_ZERO_WRONG_NAMED_CALIBRATION")
    observed = gate["observer_counts"]
    need(set(observed) == set(PROVIDERS), "R35_FOUR_OBSERVERS")
    for provider, values in observed.items():
        need(set(values) == {"attempted", "returned", "nonempty", "empty"}
             and integer(values["attempted"], size, size) and integer(values["returned"], size, size)
             and integer(values["nonempty"], 0, size) and integer(values["empty"], 0, size)
             and values["nonempty"] + values["empty"] == size, "R35_COMPLETE_OBSERVER_DENOMINATOR:" + provider)
    seals = gate["observer_seals"]
    need(set(seals) == set(PROVIDERS) and all(set(v) == {"sealed_sha256", "completion_sha256"}
         and all(is_hash(h) for h in v.values()) for v in seals.values()), "R35_OBSERVER_SEALS")


def recompute_blind(design, manifest, anonymous, gate, protocol):
    """Recreate every fixed-cut decision before comparing the public counts."""
    expected = rows(design["rows"], 144, "R35_BLIND_DESIGN_ROSTER")
    audio = rows(manifest["rows"], 144, "R35_BLIND_AUDIO_ROSTER")
    measured = rows(anonymous["rows"], 144, "R35_BLIND_PREDICTION_ROSTER")
    need(set(anonymous) == {"rows"} and set(expected) == set(audio) == set(measured)
         and type(manifest.get("schema")) is int and manifest["schema"] == 1
         and manifest.get("sample_rate") == 16000
         and len({r["pcm_sha256"] for r in audio.values()}) == 144, "R35_BLIND_PCM_UNIVERSE")
    parents = {p["parent_id"]: p for p in protocol["source_parents"] if p["role"] == "scorer_blind"}
    need(len(parents) == 12 and len({p["engine"] for p in parents.values()}) == 2
         and set(Counter(p["engine"] for p in parents.values()).values()) == {6}, "R35_BLIND_SOURCE_PARENTS")
    own = dict.fromkeys(NAMES, 0)
    engines = {p["engine"]: dict.fromkeys(NAMES, 0) for p in parents.values()}
    decisions, denominators = Counter(), Counter()
    false = {name: 0 for name in ("MERO", "VOSEN")}
    wrong = 0
    for ident, item in expected.items():
        native, result = audio[ident], measured[ident]
        parent, intended = item["parent_id"], item["condition_id"]
        need(parent in parents and item["voice_family"] == parent and item["engine"] == parents[parent]["engine"]
             and intended in NAMES + OPEN, "R35_SOURCE_IDENTITY_JOIN")
        need(set(native) == {"id", "samples", "wav_sha256", "pcm_sha256"}
             and integer(native["samples"], 2320, 160000)
             and is_hash(native["wav_sha256"]) and is_hash(native["pcm_sha256"])
             and set(result) == {"id", "pcm_sha256", "result"}
             and result["pcm_sha256"] == native["pcm_sha256"], "R35_ANONYMOUS_PCM_JOIN")
        value = result["result"]
        need(set(value) == {"prediction", "raw", "margin"} and value["raw"] in NAMES + ("OTHER",)
             and type(value["margin"]) in (int, float) and math.isfinite(value["margin"]), "R35_FROZEN_MEASUREMENT")
        actual = value["raw"] if value["raw"] in CUTS and value["margin"] > CUTS[value["raw"]] else "OTHER"
        need(value["prediction"] == actual, "R35_FIXED_CUT_READBACK")
        decisions[actual] += 1
        for name in false:
            denominators[name] += intended != name
        if actual == intended and actual in own:
            own[actual] += 1
            engines[item["engine"]][actual] += 1
        elif actual in own:
            wrong += 1
            if actual in false:
                false[actual] += 1
    for parent in parents:
        need(Counter(row["condition_id"] for row in expected.values() if row["parent_id"] == parent)
             == dict.fromkeys(NAMES + OPEN, 1), "R35_WHOLE_PARENT_FACTORIAL")
    counts = dict(own_supported=own, by_engine=engines, target_false_accepts=false,
                  wrong_named_acceptances=wrong, engine_support={k: sum(v.values()) for k, v in engines.items()})
    need(gate["counts"] == counts and gate["decisions"] == dict(decisions)
         and gate["target_non_target_denominator"] == dict(denominators), "R35_RECOMPUTED_BLIND_VERDICT")


def verify_blobs(blobs, entry):
    need(set(blobs) == set(FILES) and set(entry.get("files", {})) == set(FILES)
         and all(isinstance(blobs[name], bytes) and digest(blobs[name]) == entry["files"][name] for name in FILES),
         "R35_EXACT_ENTRY_BYTES")
    doc = {name: decode(value) for name, value in blobs.items()}
    pins = entry["files"]
    p, reg, gate, cal, lock, receipt = [doc[n] for n in (
        "PROTOCOL.json", "REGISTRATION.json", "GATE.json", "CALIBRATION.json", "THRESHOLDS.json", "ADMISSION.json")]
    trust = round_identity(pins["PROTOCOL.json"], p, pins["MODEL.json"])
    study = trust["study_id"]
    need(entry.get("schema") == "kws-r35-final-ipa-entry-v1" and entry.get("study_id") == study
         and entry.get("intake_sha256") == trust["verification_files"]["intake_g1.py"]
         and entry.get("training_authority") is False, "R35_EXACT_INTAKE_ENTRY")
    need(reg.get("schema") == "kws-r35-formal-registration-v1" and reg.get("study_id") == study
         and reg.get("training_authority") is False and reg.get("protocol_sha256") == pins["PROTOCOL.json"]
         and reg.get("candidate_model_sha256") == pins["MODEL.json"]
         and reg.get("source_parents") == p.get("source_parents")
         and reg.get("source_implementation_sha256") == p.get("source_implementation_sha256")
         and reg.get("observer_implementation_sha256") == p.get("observer_implementation_sha256")
         and reg.get("source_plan_sha256") == p.get("source_plan_sha256")
         and reg.get("history_file_sha256") == p.get("history_sha256"), "R35_PRIVATE_REGISTRATION_BINDING")
    for value, role, size in ((cal, "scorer_calibration", 72), (gate, "scorer_blind", 144)):
        verdict(value, role, study)
        planned = reg["preregistered"][role]
        need(planned["planned"] == size and value.get("batch_id") == planned["batch_id"]
             and value.get("design_sha256") == planned["design_sha256"]
             and value.get("source_registration_sha256") == pins["REGISTRATION.json"]
             and value.get("protocol_sha256") == pins["PROTOCOL.json"]
             and value.get("scorer_sha256") == pins["MODEL.json"]
             and value.get("upstream_r35_freeze_sha256") == FREEZE
             and value.get("decision_basis") == "fixed_R35_acoustic_readout_not_ASR_consensus",
             "R35_RESULT_SOURCE_BINDING")
    need(doc["DESIGN.json"].get("role") == "scorer_blind"
         and doc["DESIGN.json"].get("batch_id") == gate["batch_id"], "R35_BLIND_DESIGN_IDENTITY")
    need(gate["design_sha256"] == pins["DESIGN.json"] and gate["source_manifest_sha256"] == pins["MANIFEST.json"]
         and gate["thresholds_sha256"] == pins["THRESHOLDS.json"]
         and gate["r35_evidence"]["score"] == pins["ANONYMOUS.json"], "R35_BLIND_FILE_BINDING")
    need(lock.get("schema") == "kws-r35-fixed-calibration-v1" and lock.get("study_id") == study
         and lock.get("thresholds") == CUTS and lock.get("threshold_fit_performed") is False
         and lock.get("training_authority") is False and lock.get("scorer") == pins["MODEL.json"]
         and lock.get("protocol_sha256") == pins["PROTOCOL.json"]
         and lock.get("upstream_r35_freeze_sha256") == FREEZE
         and lock.get("source_registration_sha256") == pins["REGISTRATION.json"]
         and lock.get("calibration_file_sha256") == pins["CALIBRATION.json"], "R35_ORIGINAL_FIXED_CALIBRATION")
    need(receipt.get("schema") == "kws-r35-g1-admission-v1" and receipt.get("study_id") == study
         and receipt.get("role") == "scorer_blind" and receipt.get("next_roles") == ["voxcpm_targets", "voxcpm_nears"]
         and receipt.get("protocol_sha256") == pins["PROTOCOL.json"] and receipt.get("scorer_sha256") == pins["MODEL.json"]
         and receipt.get("gate_sha256") == pins["GATE.json"] and receipt.get("thresholds_sha256") == pins["THRESHOLDS.json"]
         and receipt.get("source_manifest_sha256") == pins["MANIFEST.json"] and receipt.get("counts") == gate["counts"]
         and integer(receipt.get("planned_rows"), 144, 144) and integer(receipt.get("receipt_count"), 576, 576)
         and receipt.get("training_authority") is False, "R35_COLD_INTAKE_RECEIPT")
    recompute_blind(doc["DESIGN.json"], doc["MANIFEST.json"], doc["ANONYMOUS.json"], gate, p)
    return doc


def entry(root, expected=None):
    root = Path(root)
    need({p.name for p in root.iterdir()} == {"ENTRY.json", *FILES}, "R35_EXACT_ENTRY_ROSTER")
    entry_bytes = raw(root / "ENTRY.json")
    if expected is not None:
        need(is_hash(expected) and digest(entry_bytes) == expected, "R35_ENTRY_RAW_PIN")
    value = decode(entry_bytes)
    verify_blobs({name: raw(root / name) for name in FILES}, value)
    return {"protocol_sha256": SOURCE_PROTOCOL, "scoring_protocol_sha256": value["files"]["PROTOCOL.json"],
            "scorer_sha256": value["files"]["MODEL.json"], "g1_files": value["files"],
            "thresholds_sha256": value["files"]["THRESHOLDS.json"]}


def ref_parts(ref):
    need(isinstance(ref, str), "R35_FIXED_PUBLIC_REF")
    rev, sep, name = ref.partition(":")
    need(sep and re.fullmatch(r"[a-f0-9]{40}", rev) and name and not name.startswith("/")
         and not any(c.isspace() for c in name) and ".." not in name.split("/"), "R35_FIXED_PUBLIC_REF")
    return rev, name


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def public(repo, ref):
    rev, _ = ref_parts(ref)
    origin = git(repo, "remote", "get-url", "origin").decode().strip()
    need(origin in ("https://github.com/jiying2007/kws-data", "https://github.com/jiying2007/kws-data.git",
                    "git@github.com:jiying2007/kws-data.git") or re.fullmatch(
                    r"https://git\.chatgpt-team\.site/(?:[^/?#]+/)*jiying2007/kws-data(?:\.git)?", origin),
         "R35_PUBLIC_DATA_ORIGIN")
    git(repo, "merge-base", "--is-ancestor", rev, "refs/remotes/origin/main")
    return decode(git(repo, "show", ref))


def verify_public(root, repo, expected=None):
    result = entry(root, expected)
    root = Path(root)
    receipt, reg, p = [read(root / name) for name in ("ADMISSION.json", "REGISTRATION.json", "PROTOCOL.json")]
    refs = [receipt[k] for k in ("registration_ref", "calibration_ref", "blind_result_ref")]
    commits = [ref_parts(ref)[0] for ref in refs]
    need(len(set(commits)) == 3, "R35_DISTINCT_PUBLIC_COMMITMENTS")
    for left, right in zip(commits, commits[1:]):
        git(repo, "merge-base", "--is-ancestor", left, right)
    pins = result["g1_files"]
    expected_registration = dict(schema="kws-r35-formal-registration-commitment-v1", study_id=p["study_id"],
        registration_sha256=pins["REGISTRATION.json"], protocol_sha256=pins["PROTOCOL.json"],
        candidate_model_sha256=pins["MODEL.json"], history_sha256=reg["history_file_sha256"],
        design_sha256={role: reg["preregistered"][role]["design_sha256"] for role in ("scorer_calibration", "scorer_blind")},
        training_authority=False)
    expected_calibration = dict(schema="kws-r35-fixed-calibration-commitment-v1", study_id=p["study_id"],
        registration_ref=refs[0], registration_sha256=pins["REGISTRATION.json"],
        threshold_lock_file_sha256=pins["THRESHOLDS.json"], calibration_file_sha256=pins["CALIBRATION.json"],
        calibration=read(root / "CALIBRATION.json"), training_authority=False)
    expected_blind = dict(schema="kws-r35-blind-result-commitment-v1", study_id=p["study_id"],
        registration_ref=refs[0], calibration_ref=refs[1], gate_file_sha256=pins["GATE.json"],
        gate=read(root / "GATE.json"), training_authority=False)
    for ref, expected_value in zip(refs, (expected_registration, expected_calibration, expected_blind)):
        need(public(repo, ref) == expected_value, "R35_PUBLIC_COMMITMENT_BYTES")
    return result


def runtime_preflight(python, role):
    """Import only in the process that owns the dependency; never load weights."""
    need(role in RUNTIME_IMPORTS, "R35_RUNTIME_ROLE")
    path = Path(python).absolute()
    need(path.is_file(), "R35_" + role.upper() + "_PYTHON_REQUIRED")
    command = [str(path), "-I", "-B", "-c", PREFLIGHT, role, *RUNTIME_IMPORTS[role]]
    try:
        completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45, check=True)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        stderr = getattr(error, "stderr", None) or b""
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        raise ValueError("R35_" + role.upper() + "_RUNTIME_PREFLIGHT_FAILED: " + str(path)
            + "; required imports in this interpreter: " + ", ".join(RUNTIME_IMPORTS[role])
            + "; no cold intake or model call started; " + stderr[-2000:]) from error
    value = decode(completed.stdout)
    need(value.get("schema") == "kws-r35-runtime-import-preflight-v1" and value.get("role") == role
         and value.get("executable") == str(path) and value.get("executable_sha256") == sha(path.resolve())
         and value.get("imports") == list(RUNTIME_IMPORTS[role])
         and set(value.get("versions", {})) == set(RUNTIME_IMPORTS[role])
         and all(isinstance(v, str) and v for v in value["versions"].values())
         and integer(value.get("model_calls"), 0, 0), "R35_OWNING_RUNTIME_PREFLIGHT_RECEIPT")
    return value


def research_attempt(config, p):
    """One study identity shares a guard across every output and public ref."""
    study = Path(config["study"]).absolute()
    need(study.is_dir() and not any(path.is_symlink() for path in (study, *study.parents)),
         "R35_REGULAR_STUDY_DIRECTORY")
    registration = read(study / "registration.json")
    need(registration.get("schema") == "kws-r35-formal-registration-v1"
         and registration.get("study_id") == p["study_id"]
         and registration.get("protocol_sha256") == config["protocol_sha256"]
         and registration.get("candidate_model_sha256") == p["candidate_model_sha256"]
         and registration.get("source_parents") == p["source_parents"]
         and registration.get("training_authority") is False, "R35_ATTEMPT_STUDY_IDENTITY")
    identity = dict(study_id=p["study_id"], protocol_sha256=config["protocol_sha256"],
                    registration_sha256=sha(study / "registration.json"))
    key = digest(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode())
    home = study.parent / "r35-cold-intake-attempts"
    need(not any(path.is_symlink() for path in (home, *home.parents)), "R35_REGULAR_ATTEMPT_DIRECTORY")
    if os.path.lexists(home):
        need(home.is_dir() and home.stat().st_mode & 0o777 == 0o700, "R35_PRIVATE_ATTEMPT_DIRECTORY")
    # Refs, gate hashes and output paths are recorded below, never key material:
    # re-publication or a changed destination cannot authorize a second intake.
    return home / key, identity


def admit(config, output):
    """Run the original cold intake once; retain the whole attempt on failure."""
    config, output = read(config), Path(output)
    need(config.get("schema") == "kws-r35-intake-config-v1", "R35_INTAKE_CONFIG")
    need(all(isinstance(config.get(key), str) and config[key] for key in ("verifier_python", "encoder_python")),
         "R35_EXPLICIT_VERIFIER_AND_ENCODER_PYTHON_REQUIRED")
    p = read(config["protocol"])
    trust = round_identity(config["protocol_sha256"], p, sha(Path(config["candidate"]) / "MODEL.json"))
    need(sha(config["protocol"]) == config["protocol_sha256"], "R35_CONFIG_PROTOCOL_BYTES")
    formal = Path(config["intake"]).parent
    for name, pin in trust["verification_files"].items():
        need(sha(formal / name) == pin, "R35_PINNED_COLD_INTAKE_CODE:" + name)
    need(Path(config["intake"]).name == "intake_g1.py", "R35_PINNED_COLD_INTAKE_ENTRY")
    # Stopped attempts are never reopened, including when a caller chooses a new
    # output name. Engineering replay of stopped evidence is a separate tool.
    study = Path(config["study"])
    need(not any(os.path.lexists(study / name) for name in ("EXECUTION_STOP.json", "STOP.json")), "R35_TERMINAL_STUDY")
    attempt = output.with_name(output.name + ".consumer-started")
    need(not os.path.lexists(output) and not os.path.lexists(attempt), "R35_NO_PRIOR_CONSUMER_ATTEMPT")
    need(not any(path.is_symlink() for path in (output.parent, *output.parent.parents)), "R35_REGULAR_OUTPUT_PARENT")
    guard, identity = research_attempt(config, p)
    need(not os.path.lexists(guard), "R35_RESEARCH_INTAKE_ALREADY_CONSUMED")
    gate_sha256 = sha(study / "scorer_blind/assessment/GATE.json")
    inner = attempt / "entry"
    command = [str(Path(config["verifier_python"]).absolute()), "-I", "-B", str(config["intake"]), "--output", str(inner)]
    for key in ("study", "protocol", "candidate", "repo", "weights", "english_weights", "encoder_python",
                "protocol_sha256", "registration_ref", "calibration_ref", "blind_result_ref"):
        command += ["--" + key.replace("_", "-"), str(config[key])]
    # The outer verifier imports scipy through source canonicalization; the
    # frozen encoder environment does not own that dependency. Import failure
    # is a preflight failure, before consuming the single cold intake attempt.
    runtimes = {role: runtime_preflight(config[role + "_python"], role) for role in RUNTIME_IMPORTS}
    guard.parent.mkdir(mode=0o700, exist_ok=True)
    need(guard.parent.is_dir() and not guard.parent.is_symlink()
         and guard.parent.stat().st_mode & 0o777 == 0o700, "R35_PRIVATE_ATTEMPT_DIRECTORY")
    try:
        guard.mkdir(mode=0o700, exist_ok=False)
    except FileExistsError as error:
        raise ValueError("R35_RESEARCH_INTAKE_ALREADY_CONSUMED") from error
    owns_output_attempt = False
    try:
        write(guard / "STARTED.json", dict(schema="kws-r35-study-cold-intake-attempt-v1", **identity,
            gate_sha256=gate_sha256, output=str(output.absolute()), consumer_sha256=sha(__file__),
            intake_sha256=trust["verification_files"]["intake_g1.py"], runtimes=runtimes,
            registration_ref=config["registration_ref"], calibration_ref=config["calibration_ref"],
            blind_result_ref=config["blind_result_ref"], attempt=1, automatic_retry=False, training_authority=False))
        attempt.mkdir(mode=0o700)
        owns_output_attempt = True
        write(attempt / "STARTED.json", dict(schema="kws-r35-entry-consumer-attempt-v1", **identity,
            intake_sha256=trust["verification_files"]["intake_g1.py"], runtimes=runtimes,
            study_attempt_sha256=sha(guard / "STARTED.json"), study_attempt_directory=str(guard),
            attempt=1, automatic_retry=False, training_authority=False))
        # Use the same process-group supervisor as the pinned intake; source is
        # checked above, and this import never executes its model entrypoint.
        import importlib.util
        spec = importlib.util.spec_from_file_location("r35_entry_bounded_process", formal / "common.py")
        common = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(common)
        with (attempt / "private.stdout.log").open("xb") as out, (attempt / "private.stderr.log").open("xb") as err:
            common.bounded_process(command, stdout=out, stderr=err, timeout=10830,
                                   grace=trust.get("intake_cleanup_grace_seconds", 3))
        result = verify_public(inner, config["repo"])
        done = read(attempt / "entry.started/COMPLETED.json")
        need(done == {"entry_sha256": sha(inner / "ENTRY.json"), "training_authority": False, "automatic_retry": False},
             "R35_COMPLETED_ORIGINAL_COLD_INTAKE")
        completion = dict(entry_sha256=sha(inner / "ENTRY.json"),
            original_cold_completion_sha256=sha(attempt / "entry.started/COMPLETED.json"), training_authority=False)
        need(not os.path.lexists(output), "R35_NEW_OUTPUT")
        inner.rename(output)
        write(attempt / "COMPLETED.json", completion)
        write(guard / "COMPLETED.json", completion)
        return result
    except BaseException as error:
        stopped = dict(error_type=type(error).__name__, error=str(error), automatic_retry=False, training_authority=False)
        write(guard / "STOP.json", stopped)
        if owns_output_attempt:
            write(attempt / "STOP.json", stopped)
        raise


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    check = modes.add_parser("verify")
    check.add_argument("--entry", type=Path, required=True)
    check.add_argument("--entry-sha256", required=True)
    check.add_argument("--repo", type=Path, required=True)
    cold = modes.add_parser("admit")
    cold.add_argument("--config", type=Path, required=True)
    cold.add_argument("--output", type=Path, required=True)
    pre = modes.add_parser("preflight")
    pre.add_argument("--verifier-python", type=Path, required=True)
    pre.add_argument("--encoder-python", type=Path, required=True)
    a = parser.parse_args(argv)
    if a.mode == "preflight":
        print(json.dumps({role: runtime_preflight(getattr(a, role + "_python"), role)
                          for role in RUNTIME_IMPORTS}, sort_keys=True))
        return 0
    result = verify_public(a.entry, a.repo, a.entry_sha256) if a.mode == "verify" else admit(a.config, a.output)
    print(json.dumps(dict(entry_verified=True, protocol_sha256=result["scoring_protocol_sha256"],
                         g2_scoring_enabled=False, training_authority=False), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
