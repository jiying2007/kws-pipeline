"""Reproduce both seventh-study G1 batches from their sealed native observations.

The private input descriptor is a JSON object with paths to the study directory,
its complete historical PCM index and the executable ZIP under the keys
`study`, `history` and `private_archive`. Relative paths resolve against the
descriptor file. Public commitments are read from the supplied kws-data Git
object database. The calling admission command consumes this readback before
opening its G2 data packet.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

MODEL = "44841613f50099bdc5ed7d87a390dc5da22b23ce81132286a0b4187e10251cc9"
PROTOCOL = "c9401b8ca9edb8a4d8b840cfb9356fbc200f7c364510062e04b1fdc0cb8e3f57"
ARCHIVE = "1a6828a7290123e748f4b05911612ee0da7b12d141d0742862fdcea2a82690ae"
WORKER = "e2b7ec0e5524d5e5dba21062f422f0c97140964808c30085d5f52b1611cb6382"
CAL = "scorer_calibration"
BLIND = "scorer_blind"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError("SEVENTH_" + msg)


def git(repo, *args):
    return subprocess.run(
        ["git", "--no-replace-objects", "-C", str(repo), *args], check=True, stdout=subprocess.PIPE
    ).stdout


def load(p):
    return json.loads(p.read_bytes())


def public(repo, revision, pin):
    require(re.fullmatch("[0-9a-f]{40}", revision) is not None, "PUBLIC_GIT_COMMIT")
    buf = git(repo, "show", revision + ":" + pin["path"])
    require(sha(buf) == pin["sha256"], "PUBLISHED_BYTES")
    return json.loads(buf), buf


def custody(repo, pins, role):
    cand, _ = public(repo, pins["candidate"]["commit"], pins["candidate"])
    reg, rbuf = public(repo, pins["registration"]["commit"], pins["registration"])
    cal, _ = public(repo, pins["calibration"]["commit"], pins["calibration"])
    require(
        (cand["scorer_sha256"], cand["protocol_sha256"], cand["worker_sha256"])
        == (MODEL, PROTOCOL, WORKER),
        "CANDIDATE_RELEASE",
    )
    require(
        cand["executable"]["sha256"] == ARCHIVE
        and cand["formal_calls_at_freeze"] == {"calibration": 0, "blind": 0}
        and reg["training_authority"] is False,
        "MODEL_BEFORE_FORMAL_AUDIO",
    )
    require(
        (reg["scorer_sha256"], reg["protocol_sha256"], reg["worker_sha256"])
        == (MODEL, PROTOCOL, WORKER),
        "REGISTERED_IDENTITY",
    )
    trail = ["candidate", "registration", "calibration"] + (
        ["blind"] if role == BLIND else []
    )
    for prev, nxt in zip(trail, trail[1:]):
        git(
            repo,
            "merge-base",
            "--is-ancestor",
            pins[prev]["commit"],
            pins[nxt]["commit"],
        )
        require(
            pins[prev]["commit"] != pins[nxt]["commit"], "DISTINCT_REGISTERED_STAGES"
        )
        require(
            sha(git(repo, "show", pins[nxt]["commit"] + ":" + pins[prev]["path"]))
            == pins[prev]["sha256"],
            "EARLIER_PUBLIC_BYTES_CHANGED",
        )
    evidence = {CAL: cal}
    if role == BLIND:
        evidence[BLIND] = public(repo, pins["blind"]["commit"], pins["blind"])[0]
    for batch in evidence.values():
        require(
            batch["scorer_commit"] == pins["candidate"]["commit"]
            and batch["registration_commit"] == pins["registration"]["commit"]
            and batch["registration_sha256"] == pins["registration"]["sha256"]
            and batch["training_authority"] is False
            and (batch["scorer_sha256"], batch["protocol_sha256"]) == (MODEL, PROTOCOL),
            "PUBLIC_STUDY_LINEAGE",
        )
    require(
        cal["blind_at_commitment"] == {"observed": 0, "planned": 144, "rendered": 0},
        "LOCK_BEFORE_BLIND",
    )
    if role == BLIND:
        blind = evidence[BLIND]
        require(
            blind["calibration_commit"] == pins["calibration"]["commit"]
            and blind["preblind_calibration_commitment_sha256"] == pins["calibration"]["sha256"]
            and blind["threshold_lock_file_sha256"] == cal["threshold_lock_file_sha256"]
            and blind["gate"]["thresholds_sha256"] == cal["canonical_threshold_lock_sha256"],
            "BLIND_PREDECESSOR_LOCK",
        )
    return rbuf, evidence


def replay(
    *,
    inputs,
    producer_repo,
    native_runtime,
    registration_sha256,
    result_commit=None,
    result_sha256=None,
    calibration_only=False
):
    require(registration_sha256 == PINS["registration"]["sha256"], "REGISTERED_SOURCE")
    role = CAL if calibration_only else BLIND
    required_stages = {"candidate", "registration", "calibration"}
    if role == BLIND:
        required_stages.add("blind")
    require(required_stages <= set(PINS), "AUTHENTICATED_STAGE_PUBLICATION_PENDING")
    if role == BLIND:
        require(
            result_commit == PINS["blind"]["commit"]
            and result_sha256 == PINS["blind"]["sha256"],
            "INDEPENDENT_RESULT_IDENTITY",
        )
    else:
        require(result_commit is None and result_sha256 is None, "CALIBRATION_ONLY")
    require(inputs is not None and native_runtime is not None and producer_repo is not None,
            "PRIVATE_INPUTS_NATIVE_RUNTIME_AND_PRODUCER_REQUIRED")
    descriptor = Path(inputs).resolve()
    info = load(descriptor)
    require(
        set(info) == {"study", "history", "private_archive"}, "PRIVATE_INPUT_DESCRIPTOR"
    )
    paths = {k: (descriptor.parent / v).resolve(strict=True) for k, v in info.items()}
    archive = paths["private_archive"]
    require(sha(archive.read_bytes()) == ARCHIVE, "EXECUTABLE_ARCHIVE")
    repo = Path(producer_repo).resolve()
    rbuf, publications = custody(repo, PINS, role)
    results = {}
    with tempfile.TemporaryDirectory(prefix="seventh-g1-native-readback-") as td:
        work = Path(td)
        registration = work / "registration.json"
        registration.write_bytes(rbuf)
        # Anchoring all executable ZIP bytes first permits reuse of the enrolled artifact without installing code on the downstream host.
        method = work / "method"
        method.mkdir()
        with zipfile.ZipFile(archive) as z:
            ind = json.loads(z.read("SHA256SUMS.json"))
            names = z.namelist()
            require(
                len(set(names)) == len(names) == 140
                and set(ind) | {"SHA256SUMS.json"} == set(names),
                "EXECUTABLE_INDEX",
            )
            for name, pin in ind.items():
                p = Path(name)
                raw = z.read(name)
                require(
                    not p.is_absolute()
                    and ".." not in p.parts
                    and p.as_posix() == name
                    and sha(raw) == pin,
                    "EXECUTABLE_MEMBER",
                )
                target = method / p
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
        for stage, pub in publications.items():
            r = paths["study"] / stage
            key = "calibration" if stage == CAL else "gate"
            g = pub[key]
            pred = r / "composite/anonymous.json"
            observed = sha(pred.read_bytes())
            require(
                observed == g["anonymous_sha256"]
                and sha((r / "controls/blind/manifest.json").read_bytes())
                == pub["source_manifest_sha256"],
                "REGISTERED_SCORE_BATCH",
            )
            require(
                (r / "runtime").resolve(strict=True)
                == Path(native_runtime).resolve(strict=True)
                and (r / "runtime/phoneme/bin/python").is_file(),
                "NATIVE_RUNTIME",
            )
            out = work / (stage + "-evidence")
            args = [
                "--study",
                paths["study"],
                "--registration",
                registration,
                "--registration-sha",
                registration_sha256,
                "--role",
                stage,
                "--history",
                paths["history"],
                "--predictions-sha",
                observed,
                "--output",
                out,
            ]
            if stage == BLIND:
                args += [
                    "--calibration-lock-sha",
                    publications[CAL]["threshold_lock_file_sha256"],
                ]
            cmd = [sys.executable, "-B", method / "g1.py", *args]
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("PYTHONHOME", "PYTHONPATH", "PYTHONOPTIMIZE")
            }
            env.update(
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                HF_HUB_OFFLINE="1",
                PYTHONNOUSERSITE="1",
                TRANSFORMERS_OFFLINE="1",
            )
            completed = subprocess.run(cmd, cwd=method, env=env)
            require(
                completed.returncode in (0, 2) and out.is_dir(), "COLD_NATIVE_REPLAY"
            )
            gatefile = "CALIBRATION.json" if stage == CAL else "GATE.json"
            gate = load(out / gatefile)
            require(
                gate == g and gate["passed"] == (completed.returncode == 0),
                "VERIFIED_GATE_VS_PUBLIC",
            )
            files = {p.name: sha(p.read_bytes()) for p in out.iterdir()}
            required_files = {"FINAL_IPA_EVIDENCE.json", "PRIVATE_CONFUSION.json", gatefile}
            if stage == CAL:
                required_files.add("THRESHOLDS.json")
            require(
                set(files) == required_files
                and {p.name for p in (r / "assessment").iterdir()} == required_files
                and all(
                    sha((r / "assessment" / n).read_bytes()) == pin
                    for n, pin in files.items()
                ),
                "ORIGINAL_ASSESSMENT_BYTES",
            )
            require(files[gatefile] == pub[key + "_file_sha256"], "PUBLISHED_ASSESSMENT_BYTES")
            if stage == CAL:
                require(
                    files["THRESHOLDS.json"] == pub["threshold_lock_file_sha256"],
                    "ORIGINAL_LOCK",
                )
            n = gate["planned_rows"]
            require(n == (72 if stage == CAL else 144) and gate["receipt_count"] == 4 * n, "ALL_FIRST_RETURNS")
            results[stage] = dict(
                passed=gate["passed"],
                rows=n,
                captures=gate["receipt_count"],
                assessment_files_sha256=files,
            )
    return dict(
        schema="english-kws-v7-seventh-g1-readback-v1",
        batches=results,
        source_registration_sha256=registration_sha256,
        scorer_sha256=MODEL,
        protocol_sha256=PROTOCOL,
        training_authorized=False,
        data_admitted=False,
    )


# Replaced from actual Git object IDs and hashes after each formal stage publishes its authenticated aggregate.
REGISTRATION = "2aa4ed463dbc701f6802d1b12914cf3901a18133b0359a2c2a596f10bbe1d9fe"
PINS = {
    "blind": {
        "commit": "eb9659b0859b261aef9e5cde08647887080fa71e",
        "path": "research/final-ipa-sources/iteration7/blind-result.json",
        "sha256": "72d19ce3fd2c0ac4418cc0eaf8df3b6a65b1caddc53ef3f6382390fbab589b45"
    },
    "calibration": {
        "commit": "53c417fef9e50d827bc6292b957be03eec4a2cc4",
        "path": "research/final-ipa-sources/iteration7/calibration-result.json",
        "sha256": "3160c29f913894960f5c66ce810eda43841390621a3426afb279ad93f578c42b"
    },
    "candidate": {
        "commit": "ed8cd34f9614b1ee79a6b4ac711dcd628fc966f5",
        "path": "research/final-ipa-sources/iteration7/candidate.json",
        "sha256": "6cc2873a6ebdb552763d34dbd451cba65395c0b8abb52eea384368b63cd262b9"
    },
    "registration": {
        "commit": "c77e34882225916062db887de49425f28e1a1fb4",
        "path": "research/final-ipa-sources/iteration7/registration.json",
        "sha256": "2aa4ed463dbc701f6802d1b12914cf3901a18133b0359a2c2a596f10bbe1d9fe"
    }
}
