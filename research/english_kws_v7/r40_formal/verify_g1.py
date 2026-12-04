"""Qualify fixed R35 cuts, then verify the original 144-row G1 requirements.

No ASR text becomes a label. Empty original text returns remain diagnostic
records and remain in the planned denominator. Missing/failed returns fail the
batch. Cold replay uses the original R35 encoders and readout without refitting.
"""
import argparse
import array
import ast
from collections import Counter
import importlib.util
import itertools
import math
import os
from pathlib import Path
import re
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r40_formal.common import (BLAS_ENVIRONMENT, BLIND, CAL, CUTS, FREEZE, HERE, NAMES, PROVIDERS, READOUT, ROLES,
                    STUDY_ID, TIMEOUTS, WORKER_ARCHIVE, bounded_process, check_calibration_commitment,
                    check_registration, check_runtime, completed_source, encoder_runtime_receipt,
                    fixed_prediction, manifest, need, protocol, read, regular, require_runtime, runtime_spec,
                    sha, supervised_stage, table, write)


def roster(folder, suffix, ids):
    need({p.name[:-len(suffix)] for p in folder.glob("*" + suffix)} == set(ids),
         "COMPLETE_ORIGINAL_FILE_ROSTER:" + suffix)


def floats(raw):
    need(len(raw) % 4 == 0, "FLOAT32_BYTES")
    values = array.array("f")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    need(all(math.isfinite(x) for x in values), "FINITE_FLOAT32")
    return values


def argmax(values):
    need(len(values) % 392 == 0, "XLSR_LOGIT_WIDTH")
    return [max(range(392), key=lambda j: values[i + j]) for i in range(0, len(values), 392)]


def npy(raw):
    need(raw[:6] == b"\x93NUMPY" and raw[6:8] in (b"\x01\0", b"\x02\0"), "NUMPY_FORMAT")
    width = 2 if raw[6] == 1 else 4
    length = int.from_bytes(raw[8:8 + width], "little")
    need(0 < length < 65536, "BOUNDED_NUMPY_HEADER")
    offset = 8 + width + length
    header = ast.literal_eval(raw[8 + width:offset].decode("latin1"))
    need(set(header) == {"descr", "shape", "fortran_order"} and header["fortran_order"] is False,
         "C_ORDER_NUMERIC_ARRAY")
    return header, raw[offset:]


def native_return(folder, ident, provider, seal, capture, samples):
    path = folder / (ident + ".native-return.json")
    need(sha(path) == seal["native_return"], "SEALED_NATIVE_FIRST_RETURN")
    envelope = read(path)
    need(envelope.get("schema") == "kws-private-native-first-return-v1"
         and envelope.get("provider") == provider and envelope.get("structurally_complete") is True
         and envelope.get("capture_before_materialization") is True
         and envelope.get("quality_validation_applied") is False, "COMPLETE_NATIVE_RETURN_SNAPSHOT")
    payloads = envelope["payload_files"]
    need(isinstance(payloads, dict) and set(payloads) == {p.name for p in folder.glob(ident + ".native-return-*.bin")},
         "EXACT_NATIVE_PAYLOAD_ROSTER")
    for name, pin in payloads.items():
        need(re.fullmatch(re.escape(ident) + r"\.native-return-[0-9]{3}\.bin", name)
             and set(pin) == {"bytes", "sha256"} and type(pin["bytes"]) is int
             and (folder / name).stat().st_size == pin["bytes"] and sha(folder / name) == pin["sha256"],
             "ORIGINAL_NATIVE_PAYLOAD_BYTES")
    value = envelope["value"]
    if provider == "phoneme":
        logits = value["fields"]["logits"]
        need(logits["type"] == "torch.Tensor" and logits["dtype"] == "torch.float32"
             and logits["shape"] == [1, 1 + (samples - 400) // 320, 392]
             and logits["device"] == "cpu" and logits["byteorder"] == "little"
             and logits["file"] in payloads
             and sha(folder / logits["file"]) == capture["logits_sha256"],
             "FIRST_NATIVE_LOGITS_MATCH_MATERIALIZED_BYTES")
        return
    if provider == "qwen":
        need(value["type"] == "builtins.list" and len(value["items"]) == 1, "ORIGINAL_QWEN_RETURN_LIST")
        text = value["items"][0]["fields"]["text"]
    elif provider == "whisper":
        text = value["fields"]["text"]
    else:
        fields = value["fields"]
        need(fields["returncode"] == {"type": "builtins.int", "value": 0}, "ORIGINAL_PARAKEET_RETURN_CODE")
        for field in ("stdout", "stderr"):
            original = fields[field]
            need(original["type"] == "builtins.str" and type(original["value"]) is str
                 and regular(folder / (ident + ".native-" + field)).read_bytes() == original["value"].encode("utf-8"),
                 "ORIGINAL_PARAKEET_PROCESS_OUTPUT")
        text = dict(fields["stdout"], value=fields["stdout"]["value"].strip())
    need(text["type"] == "builtins.str" and type(text["value"]) is str
         and text["value"] == capture["transcript"], "ORIGINAL_NATIVE_TEXT_JOIN")


def observers(stage, rows, p, registration_sha):
    ids = [row["id"] for row in rows]
    manifest_sha = sha(stage / "controls/blind/manifest.json")
    totals, seals = {}, {}
    for provider in PROVIDERS:
        folder = stage / "observations" / provider
        need(not any(folder.glob("*FAILED*")) and not any(folder.glob("*.failed.json")), "NO_OBSERVER_FAILURE")
        done = read(folder / "COMPLETED.json")
        child = read(folder / "CHILD_COMPLETED.json")
        start = read(folder / "STARTED.json")
        need(all(done[k] == v for k, v in child.items()) and done["exit_code"] == 0
             and done["provider"] == provider and done["manifest_sha256"] == manifest_sha
             and done["attempted_forwards"] == done["returned_forwards"] == done["captures"] == len(rows)
             and done["formal_study_evidence"] is True and done["formal_gate_authority"] is False
             and done["training_authority"] is False and done["automatic_retry"] is False,
             "COMPLETE_ORIGINAL_OBSERVATION_BATCH")
        need(start["launcher"]["sha256"] == p["observer_implementation_sha256"]
             and start["worker_archive"]["sha256"] == WORKER_ARCHIVE
             and start["arguments"]["manifest_sha256"] == manifest_sha
             and start["arguments"]["role"] == stage.name
             and start["arguments"]["registration_sha256"] == registration_sha,
             "REGISTERED_OBSERVER_INVOCATION")
        for field, name in (("private_stdout", "private.stdout.log"), ("private_stderr", "private.stderr.log")):
            need(sha(folder / name) == done[field]["sha256"]
                 and (folder / name).stat().st_size == done[field]["bytes"], "ORIGINAL_PRIVATE_PROCESS_LOG")
        pre = read(folder / "preflight.json")
        need(pre["provider"] == provider and pre["manifest"] == manifest_sha and pre["rows"] == len(rows)
             and pre["network_connect_denied"] is True and pre["identity"] == p["identities"][provider]
             and pre["runtime_lock"] == p["worker_files"][provider + ".lock"], "FROZEN_OBSERVER_PREFLIGHT")
        worker_pins = read(folder / "WORKER_FILES.json")
        need(pre["worker_files"] == worker_pins
             and {name: value["sha256"] for name, value in worker_pins.items()} == p["worker_files"],
             "ORIGINAL_WORKER_FILES")
        for name, pin in worker_pins.items():
            file = folder / "frozen-worker" / name
            need(sha(file) == pin["sha256"] and file.stat().st_size == pin["bytes"], "ORIGINAL_WORKER_BYTES")
        assets = read(folder / "frozen-worker/pins.json")[provider]
        need(set(pre["assets"]) == set(assets) and all(
            all(pre["assets"][name][key] == value for key, value in pin.items()) for name, pin in assets.items()),
            "ORIGINAL_ASSET_READBACK")
        lock = read(folder / "model-lock.json")
        need(sha(folder / "model-lock.json") == p["native_initialization_sha256"][provider]
             and lock == read(folder / "EXPECTED_INITIALIZATION_LOCKS.json")[provider]
             and sha(folder / "model-lock.json") == read(folder / "MODEL_INITIALIZATION_RETURNED.json")["model_lock_sha256"],
             "ORIGINAL_NATIVE_INITIALIZATION")
        need(sha(folder / "sealed.json") == done["sealed_sha256"], "ORIGINAL_OBSERVER_SEAL")
        sealed = read(folder / "sealed.json")["rows"]
        need([row["id"] for row in sealed] == ids, "SAME_ORDERED_INPUT_ROSTER")
        for suffix in (".started.json", ".returned.json", ".capture.json", ".native-return.json"):
            roster(folder, suffix, ids)
        nonempty = 0
        if provider == "phoneme":
            vocab = read(folder / "model-metadata/vocab.json")
            reverse = {value: key for key, value in vocab.items()}
            for name, pin in lock["files"].items():
                if name != "pytorch_model.bin":
                    need(sha(folder / "model-metadata" / name) == pin["sha256"], "PHONEME_METADATA")
        for index, (row, seal) in enumerate(zip(rows, sealed, strict=True), 1):
            ident = row["id"]
            cap = read(folder / (ident + ".capture.json"))
            began = read(folder / (ident + ".started.json"))
            returned = read(folder / (ident + ".returned.json"))
            need(seal["input"] == cap["input"] == began["input"] == returned["input"] == row["pcm_sha256"]
                 and sha(folder / (ident + ".capture.json")) == seal["capture"]
                 and began["attempts"] == 1 and began["sequence"] == index
                 and began["maximum_native_forwards"] == len(rows) and began["manifest_sha256"] == manifest_sha
                 and returned["native_return"] is True, "FIRST_RETURN_CUSTODY")
            native_return(folder, ident, provider, seal, cap, row["samples"])
            if provider == "phoneme":
                for suffix, field in ((".f32", "logits_sha256"), (".normalized.f32", "normalized_input_sha256"),
                                      (".mask.i32", "mask_sha256")):
                    need(sha(folder / (ident + suffix)) == cap[field], "NATIVE_TENSOR_BYTES")
                raw = regular(folder / (ident + ".f32")).read_bytes()
                need(len(raw) == (1 + (row["samples"] - 400) // 320) * 392 * 4, "NATIVE_FRAME_LENGTH")
                frame_ids = argmax(floats(raw))
                tokens = [reverse[value] for value, _ in itertools.groupby(frame_ids) if value not in (0, 1, 2, 3)]
                need(frame_ids == cap["frame_ids"] and tokens == cap["tokens"], "RECOMPUTED_NATIVE_CTC")
                need((folder / (ident + ".normalized.f32")).stat().st_size == 4 * row["samples"]
                     and (folder / (ident + ".mask.i32")).read_bytes() == b"\x01\0\0\0" * row["samples"],
                     "ORIGINAL_NORMALIZED_INPUT_GEOMETRY")
                nonempty += bool(tokens)
            else:
                need(type(cap["transcript"]) is str, "VERBATIM_ORIGINAL_TRANSCRIPT")
                nonempty += bool(cap["transcript"].strip())
                if provider == "parakeet":
                    need(read(folder / (ident + ".native-process-returned.json"))["returncode"] == 0,
                         "PARAKEET_NATIVE_PROCESS_RETURN")
        totals[provider] = {"attempted": len(rows), "returned": len(rows), "nonempty": nonempty,
                            "empty": len(rows) - nonempty}
        seals[provider] = {"sealed_sha256": done["sealed_sha256"], "completion_sha256": sha(folder / "COMPLETED.json")}
    return totals, seals


def scores(directory, stage, rows, p, registration_sha):
    ids = [row["id"] for row in rows]
    size = len(rows)
    manifest_sha = sha(stage / "controls/blind/manifest.json")
    evidence = {}
    for kind, channels in (("english", 768), ("native", 1024), ("score", None)):
        folder = directory / kind
        need(not (folder / "failed.json").exists(), "NO_R35_STAGE_FAILURE")
        done = read(folder / "completed.json")
        reg = read(folder / "registration.json")
        need(done["stage"] == kind and done["attempted"] == done["returned"] == done["completed"] == size
             and done["manifest_sha256"] == manifest_sha and done["training_authority"] is False,
             "COMPLETE_R35_STAGE")
        need(reg["stage"] == kind and reg["role"] == stage.name and reg["freeze_sha256"] == FREEZE
             and reg["frozen_readout_sha256"] == READOUT and reg["cutoffs"] == list(CUTS.values())
             and reg["runner_sha256"] == p["verification_files"]["run_stage.py"]
             and reg["protocol_sha256"] == sha(stage.parent / "protocol.json")
             and reg["manifest_sha256"] == manifest_sha and reg["source_registration_sha256"] == registration_sha
             and reg["source_labels_opened"] is False, "FIXED_ANONYMOUS_R35_IDENTITY")
        evidence[kind + "_supervisor"] = supervised_stage(folder, p, registration_sha,
                                                          sha(stage.parent / "protocol.json"))
        for suffix in (".started.json", ".returned.json"):
            roster(folder, suffix, ids)
        if kind == "score":
            need(sha(folder / "anonymous-predictions.json") == done["prediction_sha256"]
                 and done["source_labels_opened"] is False, "FROZEN_PREDICTION_SEAL")
            evidence[kind] = done["prediction_sha256"]
            continue
        expected_runtime = runtime_spec(p, kind)
        loaded_sha = encoder_runtime_receipt(folder, kind, p, registration_sha, sha(stage.parent / "protocol.json"))
        evidence[kind + "_runtime"] = loaded_sha
        need(sha(folder / "features.npz") == done["archive_sha256"], "ENCODER_ARCHIVE_SEAL")
        with zipfile.ZipFile(folder / "features.npz") as archive:
            need(sorted(archive.namelist()) == ["features.npy", "ids.npy"], "NUMERIC_ARCHIVE_MEMBERS")
            meta, raw_ids = npy(archive.read("ids.npy"))
            need(meta["descr"] == "<U32" and meta["shape"] == (size,)
                 and [raw_ids[i:i + 128].decode("utf-32-le").rstrip("\0") for i in range(0, len(raw_ids), 128)] == ids,
                 "ENCODER_ORDERED_IDS")
            meta, raw_features = npy(archive.read("features.npy"))
            width = 3 * 15 * channels * 4
            need(meta["descr"] == "<f4" and meta["shape"] == (size, 3, 15, channels)
                 and len(raw_features) == size * width, "ENCODER_GEOMETRY")
            floats(raw_features)
        for index, row in enumerate(rows):
            ident = row["id"]
            began = read(folder / (ident + ".started.json"))
            first = read(folder / (ident + ".forward-returned.json"))
            returned = read(folder / (ident + ".returned.json"))
            need(began["attempt"] == 1 and began["pcm_sha256"] == first["pcm_sha256"] == returned["pcm_sha256"] == row["pcm_sha256"]
                 and sha(folder / (ident + ".npy")) == first["feature_sha256"] == returned["feature_sha256"],
                 "ENCODER_FIRST_RETURN")
            need(began.get("model_loaded_sha256") == first.get("model_loaded_sha256") == loaded_sha,
                 "ENCODER_ROW_RUNTIME_JOIN")
            check_runtime(began.get("observed_runtime"), expected_runtime)
            check_runtime(first.get("observed_runtime"), expected_runtime)
            meta, raw = npy(regular(folder / (ident + ".npy")).read_bytes())
            need(meta["descr"] == "<f4" and meta["shape"] == (3, 15, channels)
                 and raw == raw_features[index * width:(index + 1) * width], "NPY_TO_NPZ_EXACT_JOIN")
            if kind == "native":
                need(sha(folder / (ident + ".f32")) == first["logits_sha256"], "NATIVE_LOGIT_FIRST_RETURN")
                original_raw = regular(stage / "observations/phoneme" / (ident + ".f32")).read_bytes()
                replay_raw = regular(folder / (ident + ".f32")).read_bytes()
                original, replay = floats(original_raw), floats(replay_raw)
                need(len(original) == len(replay), "NATIVE_REPLAY_SHAPE")
                errors = [abs(a - b) for a, b in zip(original, replay, strict=True)]
                left, right = argmax(original), argmax(replay)
                comparison = {"id": ident, "exact": original_raw == replay_raw,
                              "maximum_absolute_error": max(errors), "mean_absolute_error": sum(errors) / len(errors),
                              "argmax_agreement": sum(a == b for a, b in zip(left, right, strict=True)) / len(left)}
                recorded = read(folder / (ident + ".comparison.json"))
                need(recorded in done["native_observer_comparisons"] and recorded["id"] == ident
                     and recorded["exact"] == comparison["exact"] and all(math.isclose(recorded[k], comparison[k], rel_tol=1e-12, abs_tol=1e-12)
                     for k in ("maximum_absolute_error", "mean_absolute_error", "argmax_agreement")), "REPLAY_MEASUREMENT_READBACK")
                need(comparison["maximum_absolute_error"] <= .001 and comparison["mean_absolute_error"] <= .0001
                     and comparison["argmax_agreement"] >= .999, "ORIGINAL_NATIVE_REPLAY_TOLERANCE")
        evidence[kind] = done["archive_sha256"]
    predictions = table(read(directory / "score/anonymous-predictions.json")["rows"])
    need(set(predictions) == set(ids), "COMPLETE_FROZEN_PREDICTIONS")
    for row in rows:
        ident = row["id"]; value = predictions[ident]["result"]
        start = read(directory / "score" / (ident + ".started.json"))
        need(predictions[ident]["pcm_sha256"] == start["pcm_sha256"] == row["pcm_sha256"] and start["attempt"] == 1
             and value == read(directory / "score" / (ident + ".returned.json"))
             and set(value) == {"prediction", "raw", "margin"} and value["raw"] in (*NAMES, "OTHER")
             and type(value["margin"]) in (int, float) and math.isfinite(value["margin"]), "ORIGINAL_R35_READOUT")
        expected = fixed_prediction(value["raw"], value["margin"])
        need(value["prediction"] == expected, "UNCHANGED_STRICT_TARGET_CUTS")
    return predictions, evidence


def adjudicate(design, predictions, role):
    own = dict.fromkeys(NAMES, 0)
    engines = {row["engine"]: dict.fromkeys(NAMES, 0) for row in design["rows"]}
    target_fa = {name: 0 for name in ("MERO", "VOSEN")}
    wrong_named = 0
    decisions, denominators = Counter(), Counter()
    need(len(design["rows"]) == ROLES[role] and set(predictions) == {row["id"] for row in design["rows"]},
         "FULL_PLANNED_GATE_UNIVERSE")
    for row in design["rows"]:
        actual = predictions[row["id"]]["result"]["prediction"]
        intended = row["condition_id"]
        decisions[actual] += 1
        for target in target_fa:
            denominators[target] += intended != target
        if actual == intended and actual in own:
            own[actual] += 1; engines[row["engine"]][actual] += 1
        elif actual in own:
            wrong_named += 1
            if actual in target_fa:
                target_fa[actual] += 1
    engine_support = {name: sum(values.values()) for name, values in engines.items()}
    if role == CAL:
        passed = wrong_named == 0 and len(engines) == 2 and min(engine_support.values()) >= 1
    else:
        need(dict(denominators) == {name: 132 for name in target_fa}, "ORIGINAL_132_NONTARGETS")
        passed = len(engines) == 2 and min(own.values()) >= 10 and all(min(values.values()) >= 4 for values in engines.values()) and not any(target_fa.values())
    return {"passed": passed, "counts": {"by_engine": engines, "own_supported": own,
        "target_false_accepts": target_fa, "wrong_named_acceptances": wrong_named,
        "engine_support": engine_support}, "target_non_target_denominator": dict(denominators),
        "decisions": dict(decisions), "threshold_fit_performed": False}


def cold(a, stage, role, rows, p, output):
    output.mkdir(mode=0o700)
    source = stage / "controls/blind/manifest.json"
    env = dict(os.environ, **BLAS_ENVIRONMENT, PYTHONDONTWRITEBYTECODE="1")
    for kind in ("english", "native", "score"):
        command = [str(a.encoder_python), "-I", "-B", str(HERE / "run_stage.py"), kind,
            "--role", role, "--protocol", str(a.protocol), "--protocol-sha256", a.protocol_sha256,
            "--candidate", str(a.candidate), "--repo", str(a.repo), "--registration-ref", a.registration_ref,
            "--registration-sha256", sha(a.study / "registration.json"), "--manifest", str(source),
            "--manifest-sha256", sha(source), "--output", str(output / kind),
            "--phoneme-observer", str(stage / "observations/phoneme"),
            "--weights", str(a.weights), "--english-weights", str(a.english_weights)]
        if kind == "score":
            command += ["--english-features", str(output / "english"), "--native-features", str(output / "native")]
        write(output / (kind + ".invocation.json"), {"stage": kind, "rows": len(rows), "attempt": 1,
            "runner_sha256": p["verification_files"]["run_stage.py"], "automatic_retry": False})
        with (output / (kind + ".stdout.log")).open("xb") as stdout, (output / (kind + ".stderr.log")).open("xb") as stderr:
            bounded_process(command, env=env, stdout=stdout, stderr=stderr, timeout=TIMEOUTS["encoder_stage"],
                            grace=TIMEOUTS["cancellation_grace"]["cold_stage_parent"])
    measured, _ = scores(output, stage, rows, p, sha(a.study / "registration.json"))
    original, _ = scores(stage / "r35", stage, rows, p, sha(a.study / "registration.json"))
    need(measured == original, "COLD_R35_PREDICTIONS_DIFFER")
    for row in rows:
        for kind in ("english", "native"):
            need(sha(output / kind / (row["id"] + ".npy")) == sha(stage / "r35" / kind / (row["id"] + ".npy")),
                 "COLD_FROZEN_FEATURE_BYTES_DIFFER")
        need(sha(output / "native" / (row["id"] + ".f32")) == sha(stage / "r35/native" / (row["id"] + ".f32")),
             "COLD_FROZEN_NATIVE_BYTES_DIFFER")
    write(output / "READBACK.json", {"rows": len(rows), "english_encoder_returns": len(rows),
        "native_encoder_returns": len(rows), "readout_returns": len(rows),
        "features_byte_identical": True, "predictions_identical": True, "training_authority": False})


def batch(a, role, reg, designs, history, p):
    stage = a.study / role
    man = stage / "controls/blind/manifest.json"
    rows = manifest(man, sha(man), ROLES[role])
    source_evidence = completed_source(stage)
    # Confirm sealed anonymous model results before joining the intended programs.
    predictions, model_evidence = scores(stage / "r35", stage, rows, p, sha(a.study / "registration.json"))
    source_path = a.study / "source/study_source.py"
    need(sha(source_path) == p["source_implementation_sha256"], "REGISTERED_SOURCE_VERIFIER")
    spec = importlib.util.spec_from_file_location("registered_r40_source", source_path)
    source = importlib.util.module_from_spec(spec); spec.loader.exec_module(source)
    verified = source.verify_source(stage, designs[role], set(history))
    need(verified["rows"] == rows and not set(verified["source_hashes"]) & history,
         "FRESH_ORIGINAL_NATIVE_SOURCE")
    history.update(verified["source_hashes"])
    observed, seals = observers(stage, rows, p, sha(a.study / "registration.json"))
    cold(a, stage, role, rows, p, a.output / (role + "-cold"))
    result = adjudicate(designs[role], predictions, role)
    result.update({"schema": "kws-r35-prospective-g1-result-v1", "study_id": STUDY_ID,
        "role": role, "planned_rows": len(rows), "receipt_count": 4 * len(rows),
        "batch_id": designs[role]["batch_id"], "protocol_sha256": a.protocol_sha256,
        "scorer_sha256": p["candidate_model_sha256"], "upstream_r35_freeze_sha256": FREEZE,
        "source_registration_sha256": sha(a.study / "registration.json"),
        "source_manifest_sha256": sha(man), "design_sha256": sha(stage / "design.json"),
        "observer_counts": observed, "observer_seals": seals, "r35_evidence": model_evidence,
        "source_evidence": source_evidence,
        "decision_basis": "fixed_R35_acoustic_readout_not_ASR_consensus",
        "training_authority": False})
    return result


def run(a):
    p = protocol(a.protocol, a.protocol_sha256, a.candidate)
    require_runtime(p, "verifier", sys.executable)
    require_runtime(p, "encoder", a.encoder_python)
    if a.mode == "calibrate":
        need(a.calibration_ref is None, "CALIBRATION_CANNOT_OPEN_BLIND_DESIGN")
    reg, designs, history, _ = check_registration(a.study, a.protocol, a.protocol_sha256, a.repo,
                                                  a.registration_ref, a.calibration_ref)
    if a.mode == "calibrate":
        need(not any((a.study / BLIND / name).exists() for name in ("native", "controls", "observations", "r35")),
             "BLIND_DATA_MUST_NOT_EXIST_BEFORE_CALIBRATION_COMMIT")
    else:
        need(a.calibration_ref is not None, "CALIBRATION_COMMITMENT_REQUIRED")
        check_calibration_commitment(a.study, a.repo, a.calibration_ref, a.registration_ref, p)
    a.output.mkdir(mode=0o700, parents=False, exist_ok=False)
    write(a.output / "STARTED.json", {"mode": a.mode, "study_id": STUDY_ID, "attempt": 1,
        "protocol_sha256": a.protocol_sha256, "registration_ref": a.registration_ref,
        "calibration_ref": a.calibration_ref, "automatic_retry": False, "new_source_calls": 0})
    try:
        calibration = batch(a, CAL, reg, designs, history, p)
        if a.mode == "calibrate":
            write(a.output / "CALIBRATION.json", calibration)
            if calibration["passed"]:
                write(a.output / "THRESHOLDS.json", {"schema": "kws-r35-fixed-calibration-v1",
                    "study_id": STUDY_ID, "thresholds": CUTS, "scorer": p["candidate_model_sha256"],
                    "protocol_sha256": a.protocol_sha256, "upstream_r35_freeze_sha256": FREEZE,
                    "source_registration_sha256": sha(a.study / "registration.json"),
                    "calibration_file_sha256": sha(a.output / "CALIBRATION.json"),
                    "threshold_fit_performed": False, "training_authority": False})
            result = calibration
        else:
            need(calibration == read(a.study / CAL / "assessment/CALIBRATION.json")
                 and calibration["passed"] is True, "COLD_CALIBRATION_DIFFERS_FROM_COMMITMENT")
            result = batch(a, BLIND, reg, designs, history, p)
            result["thresholds_sha256"] = sha(a.study / CAL / "assessment/THRESHOLDS.json")
            write(a.output / "GATE.json", result)
    except BaseException as error:
        write(a.output / "STOP.json", {"error_type": type(error).__name__, "error": str(error),
            "automatic_retry": False, "training_authority": False})
        raise
    write(a.output / "COMPLETED.json", {"passed": result["passed"], "mode": a.mode,
        "automatic_retry": False, "training_authority": False})
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("calibrate", "evaluate"))
    for name in ("study", "protocol", "candidate", "repo", "weights", "english-weights", "encoder-python", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("protocol-sha256", "registration-ref"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--calibration-ref")
    return p


if __name__ == "__main__":
    import json
    result = run(parser().parse_args())
    print(json.dumps({"passed": result["passed"], "role": result["role"], "counts": result["counts"]}, sort_keys=True))
    raise SystemExit(0 if result["passed"] else 2)
