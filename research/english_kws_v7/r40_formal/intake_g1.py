"""Cold-replay one published R40 G1 result before admitting frozen R35 to G2.

The returned entry grants neither an optimizer run nor product promotion.
Registration, fixed calibration qualification and blind result must be distinct
ordered commitments on the expected public data repository's main history.
"""
import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r40_formal.common import (BLIND, CAL, HERE, NAMES, STUDY_ID, TIMEOUTS, before, bounded_process, check_calibration_commitment,
                    check_registration, need, protocol, public, read, require_runtime, sha, write)


def blind_commitment(study, registration_ref, calibration_ref):
    path = Path(study) / BLIND / "assessment/GATE.json"
    return {"schema": "kws-r35-blind-result-commitment-v1", "study_id": STUDY_ID,
            "registration_ref": registration_ref, "calibration_ref": calibration_ref,
            "gate_file_sha256": sha(path), "gate": read(path), "training_authority": False}


def passing(gate):
    need(gate.get("schema") == "kws-r35-prospective-g1-result-v1"
         and gate.get("study_id") == STUDY_ID and gate.get("role") == BLIND
         and gate.get("passed") is True and gate.get("planned_rows") == 144
         and gate.get("receipt_count") == 576 and gate.get("threshold_fit_performed") is False
         and gate.get("training_authority") is False
         and gate.get("target_non_target_denominator") == {"MERO": 132, "VOSEN": 132},
         "ORIGINAL_G1_SCALE_AND_AUTHORITY")
    counts = gate["counts"]
    own, engines, false = counts["own_supported"], counts["by_engine"], counts["target_false_accepts"]
    need(set(own) == set(NAMES) and len(engines) == 2 and all(set(values) == set(NAMES) for values in engines.values())
         and set(false) == {"MERO", "VOSEN"}
         and all(type(value) is int and value == 0 for value in false.values()), "ORIGINAL_G1_ROSTER_AND_FALSE_ACCEPTS")
    for name in NAMES:
        pieces = [values[name] for values in engines.values()]
        need(type(own[name]) is int and 10 <= own[name] <= 12
             and all(type(value) is int and 4 <= value <= 6 for value in pieces)
             and sum(pieces) == own[name], "ORIGINAL_CLASS_AND_ENGINE_FLOORS")
    decisions = gate["decisions"]
    need(set(decisions) <= set(NAMES) | {"OTHER"}
         and all(type(value) is int and 0 <= value <= 144 for value in decisions.values())
         and sum(decisions.values()) == 144
         and all(decisions.get(name, 0) >= own[name] for name in NAMES)
         and all(decisions.get(name, 0) == own[name] for name in false), "COMPLETE_G1_DECISIONS")


def run(a):
    p = protocol(a.protocol, a.protocol_sha256, a.candidate)
    require_runtime(p, "verifier", sys.executable)
    require_runtime(p, "encoder", a.encoder_python)
    check_registration(a.study, a.protocol, a.protocol_sha256, a.repo, a.registration_ref, a.calibration_ref)
    check_calibration_commitment(a.study, a.repo, a.calibration_ref, a.registration_ref, p)
    before(a.repo, a.calibration_ref, a.blind_result_ref)
    public_gate = public(a.repo, a.blind_result_ref)
    need(public_gate == blind_commitment(a.study, a.registration_ref, a.calibration_ref),
         "PUBLISHED_BLIND_RESULT_BYTES")
    gate_path = a.study / BLIND / "assessment/GATE.json"
    original = read(gate_path)
    passing(original)
    attempt = a.output.with_name(a.output.name + ".started")
    need(not a.output.exists() and not attempt.exists(), "NO_PREVIOUS_COLD_INTAKE_ATTEMPT")
    attempt.mkdir(mode=0o700, parents=False)
    write(attempt / "STARTED.json", {"study_id": STUDY_ID, "protocol_sha256": a.protocol_sha256,
          "intake_sha256": sha(__file__), "attempt": 1, "automatic_retry": False,
          "registration_ref": a.registration_ref, "calibration_ref": a.calibration_ref,
          "blind_result_ref": a.blind_result_ref, "training_authority": False})
    try:
        command = [sys.executable, "-I", "-B", str(HERE / "verify_g1.py"), "evaluate",
                   "--output", str(attempt / "cold")]
        for key in ("study", "protocol", "candidate", "repo", "weights", "english_weights", "encoder_python",
                    "protocol_sha256", "registration_ref", "calibration_ref"):
            command += ["--" + key.replace("_", "-"), str(getattr(a, key))]
        with (attempt / "private.stdout.log").open("xb") as out, (attempt / "private.stderr.log").open("xb") as err:
            bounded_process(command, stdout=out, stderr=err, timeout=TIMEOUTS["cold_intake"],
                            grace=TIMEOUTS["cancellation_grace"]["intake_verifier"])
        replayed = attempt / "cold/GATE.json"
        need(replayed.read_bytes() == gate_path.read_bytes(), "COLD_GATE_DIFFERS_FROM_PUBLISHED_RESULT")
        passing(read(replayed))
        receipt = {"schema": "kws-r35-g1-admission-v1", "study_id": STUDY_ID, "role": BLIND,
            "next_roles": ["voxcpm_targets", "voxcpm_nears"], "registration_ref": a.registration_ref,
            "calibration_ref": a.calibration_ref, "blind_result_ref": a.blind_result_ref,
            "protocol_sha256": a.protocol_sha256, "scorer_sha256": p["candidate_model_sha256"],
            "gate_sha256": sha(replayed), "thresholds_sha256": original["thresholds_sha256"],
            "source_manifest_sha256": original["source_manifest_sha256"],
            "counts": original["counts"], "planned_rows": 144, "receipt_count": 576,
            "training_authority": False}
        write(attempt / "ADMISSION.json", receipt)
        entry = attempt / "entry"
        entry.mkdir(mode=0o700)
        files = {"ADMISSION.json": attempt / "ADMISSION.json", "GATE.json": gate_path,
            "THRESHOLDS.json": a.study / CAL / "assessment/THRESHOLDS.json",
            "CALIBRATION.json": a.study / CAL / "assessment/CALIBRATION.json",
            "ANONYMOUS.json": a.study / BLIND / "r35/score/anonymous-predictions.json",
            "DESIGN.json": a.study / BLIND / "design.json", "REGISTRATION.json": a.study / "registration.json",
            "MANIFEST.json": a.study / BLIND / "controls/blind/manifest.json",
            "PROTOCOL.json": a.protocol, "MODEL.json": a.candidate / "MODEL.json"}
        for name, path in files.items():
            shutil.copyfile(path, entry / name)
        write(entry / "ENTRY.json", {"schema": "kws-r35-final-ipa-entry-v1", "study_id": STUDY_ID,
            "intake_sha256": sha(__file__), "files": {name: sha(path) for name, path in files.items()},
            "training_authority": False})
        entry.rename(a.output)
    except BaseException as error:
        write(attempt / "STOP.json", {"error_type": type(error).__name__, "error": str(error),
                                      "automatic_retry": False, "training_authority": False})
        raise
    write(attempt / "COMPLETED.json", {"entry_sha256": sha(a.output / "ENTRY.json"),
                                       "training_authority": False, "automatic_retry": False})
    return receipt


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "protocol", "candidate", "repo", "weights", "english-weights", "encoder-python", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("protocol-sha256", "registration-ref", "calibration-ref", "blind-result-ref"):
        p.add_argument("--" + name, required=True)
    return p


if __name__ == "__main__":
    import json
    print(json.dumps(run(parser().parse_args()), sort_keys=True))
