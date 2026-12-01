"""G3 readback of the registered sixth scorer through the producer's public composite-ipa command."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import english_kws_v7_b58 as custody
import english_kws_v7_final_ipa as ipa

SOURCE = "research/final-ipa-sources/iteration6/"
CANDIDATE_COMMIT = "20b6b71221925beeb184ffe0c40aa6bb56d119ed"
REGISTRATION_COMMIT = "bbd444170286a8163c11149bc6ff327e472db768"
ENTRY_COMMIT = "06dcf05f16d48b31950aeaeeb7b735da76b8b700"
THRESHOLD_COMMIT = "b123e4d6d0bc523f37713e1507c74f09128e4b79"
REGISTRATION = "ee2d7b77f87894ea994ee12c95669f69a366b4c2c955278f86e64e34c38b5a05"
MODEL = "d08d64c5a6d0e3387c113e6f97b4a1eb026d6e5f52bbb7d6c2fb4824ed8acdc5"
PROTOCOL = "fbedccc036bf766149c6802881bfb82ad119132d8edb9b9ee83ab6f8bf76f8a1"
CANDIDATE = "4bb37a8df0cfe885930c4a966d0bc30733be6bef965e97d195346f3e6179dec7"
ARCHIVE = "ce55690da90a333993a890f99187647ed6aa1d0506654fcde59d737f2967d904"
CALIBRATION = "ea61d6d4c0e405095a562507418c86132b753c458655c758eaf90fca132da29b"
THRESHOLDS = "9f51761e7c602061d22690337f529b90eef2a7b807492f1ef8614e91cbfb5535"
BLIND_RESULT = "42f88dc53662bbdc3b55f0543d7215e0922e903303845194f840efbfadf1667b"
CAL, BLIND = "scorer_calibration", "scorer_blind"
MANIFESTS = {CAL: "16c35f78549dff7bc96e595aa64557305aa4c1d49a70f5dc124045fae9bbe62b",
             BLIND: "fc0692085110afbbe6c80b4d5936d0a725a11ab7ac7f3158d4586434ac0da9fb"}
ENTRY_FILES = ("english_voxcpm_v7_evaluate.py", "final_ipa_private_bundle.py",
               "english_voxcpm_v7_generate.py", "english_voxcpm_v7_observe.py")
WORKER = custody.IDENTITY["worker_sha256"]
INPUTS = {"study", "history", "history_prefix", "challenge_manifest", "private_archive"}


def require(ok, reason):
    if not ok:
        raise ValueError("SIXTH_" + reason)


def hashed(raw, expected):
    require(hashlib.sha256(raw).hexdigest() == expected, "PUBLIC_BYTES_CHANGED")
    return json.loads(raw)


def input_paths(path):
    require(path is not None and Path(path).is_file(), "PRIVATE_STAGE_AND_ARCHIVE_REQUIRED")
    path = Path(path).resolve()
    data = json.loads(path.read_bytes())
    require(isinstance(data, dict) and set(data) == INPUTS and
            all(isinstance(value, str) and value for value in data.values()), "PRIVATE_INPUT_SCHEMA")
    return {key: (path.parent / value).resolve() for key, value in data.items()}


def public_custody(repo):
    registered = custody.git_bytes(repo, REGISTRATION_COMMIT, SOURCE + "registration.json")
    reg = hashed(registered, REGISTRATION)
    require(reg["schema"] == "kws-g1-source-registration-v6" and reg["training_authority"] is False
            and reg["scorer_sha256"] == MODEL and reg["protocol_sha256"] == PROTOCOL and reg["worker_sha256"] == WORKER,
            "SOURCE_AND_SCORER")
    for name, expected in reg["source_files"].items():
        path = SOURCE + name if name == "inventory.json" else "research/final-ipa-sources/" + name
        require(hashlib.sha256(custody.git_bytes(repo, REGISTRATION_COMMIT, path)).hexdigest() == expected,
                "REGISTERED_SOURCE_" + name)
    release = hashed(custody.git_bytes(repo, CANDIDATE_COMMIT, SOURCE + "candidate.json"), CANDIDATE)
    package = release["complete_executable_archive"]
    require(package["raw_sha256"] == ARCHIVE and package["verified_files"] == 127 and package["bytes"] == 39_168_029,
            "REGISTERED_PRIVATE_ARCHIVE")
    for name, pin in (("candidate.json", CANDIDATE), ("MODEL.json", MODEL), ("protocol.json", PROTOCOL),
                      ("development-thresholds.json", release["development_thresholds_sha256"])):
        raw = custody.git_bytes(repo, CANDIDATE_COMMIT, SOURCE + name)
        require(hashlib.sha256(raw).hexdigest() == pin and raw == custody.git_bytes(repo, THRESHOLD_COMMIT, SOURCE + name),
                "FROZEN_CANDIDATE_FILE_" + name)
    require(registered == custody.git_bytes(repo, THRESHOLD_COMMIT, SOURCE + "registration.json"), "FROZEN_REGISTRATION")
    cal = hashed(custody.git_bytes(repo, THRESHOLD_COMMIT, SOURCE + "calibration-result.json"), CALIBRATION)
    require(cal["schema"] == "kws-composite-ipa-calibration-commitment-v6" and cal["training_authority"] is False
            and cal["scorer_commit"] == CANDIDATE_COMMIT and cal["registration_commit"] == REGISTRATION_COMMIT
            and cal["canonical_threshold_lock_sha256"] == THRESHOLDS
            and cal["blind_at_commitment"] == {"observed": 0, "rendered": 0, "planned": 144}, "PREBLIND_PUBLICATION")
    return registered, reg, cal


def blind_publication(repo, commit, pin):
    require(isinstance(commit, str) and re.fullmatch("[0-9a-f]{40}", commit) and pin == BLIND_RESULT,
            "INDEPENDENT_BLIND_PUBLICATION_REQUIRED")
    custody.git(repo, "merge-base", "--is-ancestor", THRESHOLD_COMMIT, commit)
    published = hashed(custody.git_bytes(repo, commit, SOURCE + "blind-result.json"), pin)
    require(published["schema"] == "kws-composite-ipa-blind-result-v6" and published["training_authority"] is False
            and published["scorer_commit"] == CANDIDATE_COMMIT and published["registration_commit"] == REGISTRATION_COMMIT
            and published["calibration_commit"] == THRESHOLD_COMMIT
            and published["preblind_calibration_commitment_sha256"] == CALIBRATION, "BLIND_PUBLICATION_CHAIN")
    return published


def producer_command(repo, root):
    automation = root / "automation"
    automation.mkdir()
    for name in ENTRY_FILES:
        (automation / name).write_bytes(custody.git_bytes(repo, ENTRY_COMMIT, "automation/" + name))
    return automation / ENTRY_FILES[0]


def verify_output(role, stage, out, published, reg, status):
    blind = role == BLIND
    n = 144 if blind else 72
    key = "gate" if blind else "calibration"
    gate_file = "GATE.json" if blind else "CALIBRATION.json"
    expected = {"FINAL_IPA_EVIDENCE.json", "PRIVATE_CONFUSION.json", gate_file}
    if not blind:
        expected.add("THRESHOLDS.json")
    require(out.is_dir() and {p.name for p in out.iterdir()} == expected, "INCOMPLETE_PRODUCER_OUTPUT")
    hashes = {}
    for name in sorted(expected):
        data = (out / name).read_bytes()
        require(data == (stage / "assessment" / name).read_bytes(), "ORIGINAL_ARTIFACT_CHANGED_" + name)
        hashes[name] = hashlib.sha256(data).hexdigest()
    gate = hashed((out / gate_file).read_bytes(), published[key + "_file_sha256"])
    evidence = json.loads((out / "FINAL_IPA_EVIDENCE.json").read_bytes())
    require(gate == published[key] and gate["schema"] == ("kws-composite-gate-v6" if blind else "kws-composite-calibration-v6")
            and gate["source_registration_sha256"] == REGISTRATION and gate["role"] == evidence["role"] == role
            and gate["batch_id"] == evidence["batch_id"] == reg["preregistered"][role]["batch_id"]
            and gate["design_sha256"] == reg["preregistered"][role]["design_sha256"]
            and gate["scorer_sha256"] == evidence["scorer_sha256"] == MODEL
            and gate["worker_sha256"] == evidence["worker_sha256"] == WORKER
            and gate["protocol_sha256"] == evidence["protocol_sha256"] == PROTOCOL
            and type(gate["passed"]) is bool and status == (0 if gate["passed"] else 2)
            and gate["planned_rows"] == n and gate["receipt_count"] == n * 4, "SIGNED_GATE_AND_RECEIPTS")
    rows = evidence["rows"]
    require(evidence["schema"] == "kws-composite-evidence-v6" and evidence["thresholds_sha256"] == THRESHOLDS
            and evidence["rows_sha256"] == ipa.digest(rows) and len(rows) == len({r["id"] for r in rows}) == n
            and len({r["pcm_sha256"] for r in rows}) == n
            and all(set(r["receipt_sha256"]) == set(custody.MODEL_LOCKS) for r in rows), "ORIGINAL_FOUR_CAPTURES")
    if blind:
        require(gate["thresholds_sha256"] == THRESHOLDS and gate["evidence_sha256"] == ipa.digest(evidence)
                and published["gate_canonical_sha256"] == ipa.digest(gate), "PUBLIC_BLIND_GATE")
    else:
        lock = hashed((out / "THRESHOLDS.json").read_bytes(), published["threshold_lock_file_sha256"])
        require(gate["passed"] and ipa.digest(lock) == THRESHOLDS, "PUBLISHED_CALIBRATION_LOCK")
    return {"rows": n, "captures": n * 4, "passed": gate["passed"], "gate_sha256": ipa.digest(gate),
            "evidence_sha256": ipa.digest(evidence), "original_file_sha256": hashes}


def replay(*, inputs, producer_repo, native_runtime, registration_sha256, result_commit=None, result_sha256=None, calibration_only=False):
    require(registration_sha256 == REGISTRATION, "INDEPENDENT_SOURCE_REGISTRATION")
    require(producer_repo is not None, "PRODUCER_REPOSITORY_REQUIRED")
    require(native_runtime is not None and Path(native_runtime).is_dir(), "OPERATOR_NATIVE_RUNTIME_REQUIRED")
    paths = input_paths(inputs)
    repo = Path(producer_repo).resolve()
    registered, reg, cal = public_custody(repo)
    statements = {CAL: cal}
    if not calibration_only:
        statements[BLIND] = blind_publication(repo, result_commit, result_sha256)
    archive = paths["private_archive"]
    require(archive.is_file() and archive.stat().st_size == 39_168_029, "PRIVATE_ARCHIVE_SIZE")
    with archive.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == ARCHIVE, "PRIVATE_ARCHIVE_BYTES")
    runtime = Path(native_runtime).resolve()
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE")}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    batches = {}
    with tempfile.TemporaryDirectory(prefix="kws-sixth-g3-") as tmp:
        work = Path(tmp)
        entry = producer_command(repo, work)
        registration = work / "registration.json"
        registration.write_bytes(registered)
        for role, published in statements.items():
            stage = paths["study"] / role
            manifest = stage / "controls/blind/manifest.json"
            preds = stage / "composite/anonymous.json"
            gate = published["gate" if role == BLIND else "calibration"]
            require((stage / "runtime").resolve() == runtime and (runtime / "phoneme/bin/python").is_file(),
                    "STAGE_NATIVE_RUNTIME")
            require(hashlib.sha256(manifest.read_bytes()).hexdigest() == MANIFESTS[role] == published["source_manifest_sha256"]
                    and hashlib.sha256(preds.read_bytes()).hexdigest() == gate["anonymous_sha256"], "PUBLIC_ANONYMOUS_INPUTS")
            custody.check_observer_locks(stage)
            out = work / role
            cmd = [sys.executable, "-IB", entry, "composite-ipa", "--bundle", archive, "--native-runtime", runtime,
                   "--study", paths["study"], "--role", role, "--output", out, "--registration", registration,
                   "--registration-sha", REGISTRATION, "--prefix", paths["history_prefix"], "--history", paths["history"],
                   "--challenge", paths["challenge_manifest"], "--predictions-sha", gate["anonymous_sha256"]]
            if role == BLIND:
                cmd += ["--calibration-lock-sha", cal["threshold_lock_file_sha256"]]
            result = subprocess.run(cmd, cwd=work, env=env, check=False)
            require(result.returncode in (0, 2), "PRODUCTION_COMMAND_FAILED")
            batches[role] = verify_output(role, stage, out, published, reg, result.returncode)
    return {"schema": "english-kws-v7-sixth-g1-readback-v1", "source_registration_sha256": REGISTRATION,
            "producer_entry_commit": ENTRY_COMMIT, "private_archive_sha256": ARCHIVE, "verified_package_files": 127,
            "calibration_commit": THRESHOLD_COMMIT, "blind_result_commit": result_commit, "batches": batches,
            "training_authorized": False, "data_admitted": False}
