"""Replay the registered B58 producer's native observations at the G3 boundary."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import english_kws_v7_final_ipa as ipa

DIRECTORY = Path(__file__).resolve().parent
STUDY = "research/final-ipa-sources/iteration4b/"
SCORER_DIR = "research/segmental-ipa-v5/"
SCORER_COMMIT = "660f162f684ae7103149b6ddbed74b12c845df60"
REGISTRATION_COMMIT = "5c4896e9b2ceeddb43205a7be855eb0b8d985497"
CALIBRATION_COMMIT = "8b68fc52f34cfa3e79ef264e94e5d39d89f2695e"
REGISTRATION = "96dcddf0910a5e918db07ffa6673d0ba19b9f9ad2ccd440d3a29d511f5676208"
CALIBRATION = "79a56287b0bf5e875aa5c005da3ffdfc7fcbf0820189043347277699f0ad87cb"
BLIND_RESULT = "6ee6f6c39bcd7192ac96ec8d70d65677ce281c910c4fd8084da5b93f29b626e1"
THRESHOLDS = "5a91fcbce426bfbf5b0a4e9abf368ebfb4d559be7c3cccc779bca14deada4461"
IDENTITY = {
    "protocol_sha256": "ea46022acafa5344fae592bb1afc0bc64b73eff433e22c024b2c6f6a885964ff",
    "scorer_sha256": "1df69cde8e5921c865655b719e16490db43f4622a812c459b38bb56e1ae88a7b",
    "worker_sha256": "e2b7ec0e5524d5e5dba21062f422f0c97140964808c30085d5f52b1611cb6382",
}
MODEL_LOCKS = {
    "phoneme": "1e711cc24c109f30586d9617386e86e4bf8effa71e4cf2280c189bc8b7ad75b0",
    "whisper": "221b84e295071ee9aef0602c351cc093ee89b0fc4a15e685e5531302df17e7f9",
    "parakeet": "cf0dc66a629c23183fca92fb195e158bd1b61c013fe0e8c1f85fcaf0c9a1b2b6",
    "qwen": "a3fd5056a1305b3f8d79729bbf430fe2a6b63cb7001df57ce4975ed8a9b5a274",
}
ROLES = {"scorer_calibration": 72, "scorer_blind": 144}
INPUT_KEYS = {"scorer_calibration", "scorer_blind", "history", "history_prefix", "challenge_manifest"}


def require(ok, reason):
    if not ok:
        raise ValueError("B58_" + reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git(repo, *args):
    process = subprocess.run(["git", "--no-replace-objects", "-C", repo, *args],
                             capture_output=True, check=False)
    require(process.returncode == 0, "PRODUCER_GIT_OBJECTS_REQUIRED")
    return process.stdout


def git_bytes(repo, revision, path):
    return git(repo, "cat-file", "blob", revision + ":" + path)


def document(raw, digest):
    require(sha(raw) == digest, "PUBLIC_BYTES_CHANGED")
    return json.loads(raw)


def provenance(repo):
    registered = git_bytes(repo, REGISTRATION_COMMIT, STUDY + "registration.json")
    reg = document(registered, REGISTRATION)
    calibration = document(git_bytes(repo, CALIBRATION_COMMIT, STUDY + "calibration-result.json"), CALIBRATION)
    require(reg["schema"] == "kws-g1-source-registration-v4b" and reg["training_authority"] is False
            and all(reg[k] == value for k, value in IDENTITY.items()), "REGISTRATION_IDENTITY")
    require(calibration["schema"] == "kws-segmental-ipa-calibration-commitment-v5"
            and calibration["registration_commit"] == REGISTRATION_COMMIT
            and calibration["scorer_commit"] == SCORER_COMMIT and calibration["training_authority"] is False
            and calibration["canonical_threshold_lock_sha256"] == THRESHOLDS
            and calibration["blind_at_commitment"] == {"planned": 144, "rendered": 0, "observed": 0},
            "PREBLIND_COMMITMENT")
    require(git_bytes(repo, CALIBRATION_COMMIT, STUDY + "registration.json") == registered,
            "REGISTRATION_AT_COMMITMENT")
    for name, expected in reg["source_files"].items():
        # The registrar uses inventory.json as the alias of the selected iteration's inventory.
        path = STUDY + name if name == "inventory.json" else "research/final-ipa-sources/" + name
        require(sha(git_bytes(repo, REGISTRATION_COMMIT, path)) == expected, "REGISTERED_SOURCE_" + name)
    return registered, reg, calibration


def export_scorer(repo, destination):
    closure = json.loads((DIRECTORY / "b58-scorer-files.json").read_bytes())
    require(closure["commit"] == SCORER_COMMIT and
            closure["files"][SCORER_DIR + "protocol.json"] == IDENTITY["protocol_sha256"], "SCORER_REGISTRY")
    for name, expected in closure["files"].items():
        raw = git_bytes(repo, SCORER_COMMIT, name)
        # Squash merges preserve file contents but not the scorer branch's commit ancestry.
        require(sha(raw) == expected and raw == git_bytes(repo, CALIBRATION_COMMIT, name),
                "SCORER_CLOSURE_" + name)
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)


def load_inputs(path):
    require(path is not None and Path(path).is_file(), "PRIVATE_G1_INPUTS_REQUIRED")
    path = Path(path).resolve()
    data = json.loads(path.read_bytes())
    require(isinstance(data, dict) and set(data) == INPUT_KEYS
            and all(isinstance(value, str) and value for value in data.values()), "PRIVATE_INPUT_NAMES")
    return {name: (path.parent / value).resolve() for name, value in data.items()}


def public_blind(repo, result_commit, expected_result_sha256):
    require(isinstance(result_commit, str) and re.fullmatch("[0-9a-f]{40}", result_commit)
            and expected_result_sha256 == BLIND_RESULT, "INDEPENDENT_PUBLIC_BLIND_RESULT_REQUIRED")
    git(repo, "merge-base", "--is-ancestor", CALIBRATION_COMMIT, result_commit)
    raw = git_bytes(repo, result_commit, STUDY + "blind-result.json")
    result = document(raw, expected_result_sha256)
    require(result["schema"] == "kws-segmental-ipa-blind-result-v5"
            and result["training_authority"] is False and result["calibration_commit"] == CALIBRATION_COMMIT
            and result["preblind_calibration_commitment_sha256"] == CALIBRATION
            and result["registration_commit"] == REGISTRATION_COMMIT and result["scorer_commit"] == SCORER_COMMIT,
            "PUBLIC_BLIND_CUSTODY")
    return result


def check_observer_locks(run):
    for provider, expected in MODEL_LOCKS.items():
        lock = run / "observations" / provider / "model-lock.json"
        require(lock.is_file() and sha(lock.read_bytes()) == expected, "NATIVE_MODEL_LOCK_" + provider)


def verify_role(role, run, out, published, reg, status):
    blind = role == "scorer_blind"
    gate_key = "gate" if blind else "calibration"
    gate_name = "GATE.json" if blind else "CALIBRATION.json"
    for name in ("FINAL_IPA_EVIDENCE.json", gate_name, *(() if blind else ("THRESHOLDS.json",))):
        output = out / name
        require(output.is_file() and output.read_bytes() == (run / "assessment" / name).read_bytes(),
                "RAW_REPLAY_" + role + "_" + name)
    gate = document((out / gate_name).read_bytes(), published[gate_key + "_file_sha256"])
    evidence = json.loads((out / "FINAL_IPA_EVIDENCE.json").read_bytes())
    require(gate == published[gate_key] and gate["source_registration_sha256"] == REGISTRATION
            and gate["role"] == role and gate["batch_id"] == reg["preregistered"][role]["batch_id"]
            and gate["design_sha256"] == reg["preregistered"][role]["design_sha256"]
            and all(gate[k] == value == evidence[k] for k, value in IDENTITY.items())
            and type(gate["passed"]) is bool and status == (0 if gate["passed"] else 2)
            and gate["planned_rows"] == ROLES[role] and gate["receipt_count"] == 4 * ROLES[role]
            and published["source_manifest_sha256"] == sha((run / "controls/blind/manifest.json").read_bytes()),
            "GATE_CUSTODY_" + role)
    rows = evidence["rows"]
    require(evidence["schema"] == "kws-segmental-ipa-evidence-v5"
            and evidence["role"] == role and evidence["batch_id"] == gate["batch_id"]
            and evidence["thresholds_sha256"] == THRESHOLDS and evidence["rows_sha256"] == ipa.digest(rows)
            and len({row["id"] for row in rows}) == len(rows) == ROLES[role]
            and all(set(row["receipt_sha256"]) == set(MODEL_LOCKS) for row in rows), "NATIVE_EVIDENCE_" + role)
    if blind:
        require(gate["schema"] == "kws-segmental-ipa-gate-v5" and gate["thresholds_sha256"] == THRESHOLDS
                and gate["evidence_sha256"] == ipa.digest(evidence) and ipa.digest(gate) == published["gate_canonical_sha256"],
                "PUBLIC_BLIND_GATE")
    else:
        thresholds = document((out / "THRESHOLDS.json").read_bytes(), published["threshold_lock_file_sha256"])
        require(gate["schema"] == "kws-segmental-ipa-calibration-v5" and gate["passed"]
                and ipa.digest(thresholds) == THRESHOLDS, "PUBLIC_THRESHOLDS")
    return {"rows": len(rows), "captures": gate["receipt_count"], "gate_sha256": ipa.digest(gate),
            "evidence_sha256": ipa.digest(evidence), "passed": gate["passed"]}


def replay(*, inputs, producer_repo, registration_sha256, result_commit=None, result_sha256=None, calibration_only=False):
    require(registration_sha256 == REGISTRATION, "INDEPENDENT_REGISTRATION_HASH")
    require(producer_repo is not None, "PRODUCER_REPOSITORY_REQUIRED")
    paths = load_inputs(inputs)
    repo = Path(producer_repo).resolve()
    registered, reg, calibration = provenance(repo)
    results = {"scorer_calibration": calibration}
    if not calibration_only:
        results["scorer_blind"] = public_blind(repo, result_commit, result_sha256)
    received = {}
    with tempfile.TemporaryDirectory(prefix="kws-b58-replay-") as tmp:
        work = Path(tmp)
        export_scorer(repo, work / "source")
        reg_path = work / "registration.json"
        reg_path.write_bytes(registered)
        for role, statement in results.items():
            run = paths[role]
            check_observer_locks(run)
            out = work / role
            cmd = [sys.executable, "-IB", work / "source" / SCORER_DIR / "evaluate.py", "--run", run,
                   "--design", run / "design.json", "--design-sha256", reg["preregistered"][role]["design_sha256"],
                   "--source-registration", reg_path, "--source-registration-sha256", REGISTRATION,
                   "--history", paths["history"], "--history-prefix", paths["history_prefix"],
                   "--development-challenge-manifest", paths["challenge_manifest"], "--output", out]
            if role == "scorer_blind":
                cmd.extend(["--calibration-run", paths["scorer_calibration"],
                            "--lock", work / "scorer_calibration/THRESHOLDS.json", "--lock-sha256", THRESHOLDS])
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            result = subprocess.run(cmd, cwd=work, env=env, check=False)
            require(result.returncode in (0, 2), "RAW_REPLAY_FAILED_" + role)
            received[role] = verify_role(role, run, out, statement, reg, result.returncode)
    return {"schema": "english-kws-v7-b58-g1-readback-v1", "source_registration_sha256": REGISTRATION,
            "calibration_commit": CALIBRATION_COMMIT, "blind_result_commit": result_commit, "batches": received,
            "training_authorized": False, "data_admitted": False}
