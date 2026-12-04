"""One bounded anonymous encoder/readout pass with unchanged R35 model bytes."""
import argparse
import datetime
from importlib import metadata
import os
from pathlib import Path
import re
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r40_formal.common import (BLAS_ENVIRONMENT, CUTS, FREEZE, READOUT, ROLES, STAGE_SUPERVISION, STUDY_ID, TIMEOUTS,
                    bounded_process, check_preflight_file, check_runtime,
                    encoder_runtime_receipt, manifest, need, observed_runtime, protocol, public,
                    read, require_runtime, runtime_spec, sha, supervised_stage, write)


def child_arguments(a):
    result = [a.stage, "--role", a.role]
    for key in ("protocol", "candidate", "manifest", "output", "repo", "protocol_sha256",
                "manifest_sha256", "registration_sha256", "registration_ref", "weights",
                "english_weights", "phoneme_observer", "english_features", "native_features"):
        value = getattr(a, key, None)
        if value is not None:
            result += ["--" + key.replace("_", "-"), str(value)]
    return result


def require_supervised_child(a, p):
    expected = a.output.with_name(a.output.name + ".supervisor") / "STARTED.json"
    need(a.supervisor_receipt is not None and a.supervisor_receipt.absolute() == expected.absolute()
         and sha(expected) == a.supervisor_sha256, "OFFICIAL_STAGE_SUPERVISOR_REQUIRED")
    receipt = read(expected)
    need(receipt.get("schema") == STAGE_SUPERVISION["schema"]
         and receipt.get("study_id") == STUDY_ID and receipt.get("supervisor_pid") == os.getppid()
         and receipt.get("child_arguments") == child_arguments(a)
         and receipt.get("runner_sha256") == sha(__file__) == p["verification_files"]["run_stage.py"]
         and receipt.get("protocol_sha256") == a.protocol_sha256
         and receipt.get("source_registration_sha256") == a.registration_sha256
         and receipt.get("manifest_sha256") == a.manifest_sha256
         and receipt.get("timeout_seconds") == TIMEOUTS["encoder_stage"]
         and receipt.get("cleanup_grace_seconds") == TIMEOUTS["cancellation_grace"]["stage_child"]
         and receipt.get("attempt") == 1 and receipt.get("automatic_retry") is False,
         "EXACT_SINGLE_SUPERVISED_CHILD")


def supervise(a):
    """The official CLI always owns a bounded, single child and loads no model."""
    p = protocol(a.protocol, a.protocol_sha256, a.candidate)
    check_preflight_file(a.protocol.parent, p)
    require_runtime(p, "encoder", sys.executable)
    need(not a.output.exists(), "NEW_STAGE_OUTPUT_REQUIRED")
    parent = a.output.with_name(a.output.name + ".supervisor")
    parent.mkdir(mode=0o700, parents=False, exist_ok=False)
    start = parent / "STARTED.json"
    write(start, {"schema": STAGE_SUPERVISION["schema"], "study_id": STUDY_ID,
        "stage": a.stage, "role": a.role, "planned_rows": ROLES[a.role],
        "supervisor_pid": os.getpid(), "runner_sha256": sha(__file__),
        "protocol_sha256": a.protocol_sha256, "source_registration_sha256": a.registration_sha256,
        "manifest_sha256": a.manifest_sha256, "runtime_preflight_sha256": p["runtime_preflight_sha256"],
        "timeout_seconds": TIMEOUTS["encoder_stage"], "attempt": 1, "automatic_retry": False,
        "cleanup_grace_seconds": TIMEOUTS["cancellation_grace"]["stage_child"],
        "parent_model_calls": 0, "output": str(a.output.absolute()), "child_arguments": child_arguments(a)})
    command = [sys.executable, "-I", "-B", str(Path(__file__).absolute()), *child_arguments(a),
               "--supervisor-receipt", str(start), "--supervisor-sha256", sha(start)]
    began = time.monotonic()
    try:
        with (parent / "stdout.log").open("xb") as out, (parent / "stderr.log").open("xb") as err:
            bounded_process(command, stdout=out, stderr=err, timeout=TIMEOUTS["encoder_stage"],
                            env=dict(os.environ, **BLAS_ENVIRONMENT, PYTHONDONTWRITEBYTECODE="1"),
                            grace=TIMEOUTS["cancellation_grace"]["stage_child"])
        elapsed = time.monotonic() - began
        need(elapsed <= TIMEOUTS["encoder_stage"], "BOUNDED_STAGE_COMPLETION")
        done = read(a.output / "completed.json")
        need(not (a.output / "failed.json").exists() and done.get("stage") == a.stage
             and done.get("attempted") == done.get("returned") == done.get("completed") == ROLES[a.role],
             "COMPLETE_SINGLE_STAGE_CHILD")
        completion = {"schema": "kws-r40-r35-stage-supervision-completion-v1",
            "started_sha256": sha(start), "child_exit_code": 0, "child_processes": 1,
            "retry_attempts": 0, "elapsed_seconds": elapsed,
            "child_registration_sha256": sha(a.output / "registration.json"),
            "child_completed_sha256": sha(a.output / "completed.json")}
        for label in ("stdout", "stderr"):
            path = parent / (label + ".log")
            completion[label] = {"sha256": sha(path), "bytes": path.stat().st_size}
        write(parent / "COMPLETED.json", completion)
        supervised_stage(a.output, p, a.registration_sha256, a.protocol_sha256)
    except BaseException as error:
        failure = {"schema": "kws-r40-r35-stage-supervision-failure-v1",
            "started_sha256": sha(start), "error_type": type(error).__name__, "error": str(error),
            "elapsed_seconds": time.monotonic() - began, "child_exit_code": getattr(error, "returncode", None),
            "child_processes": 1, "retry_attempts": 0, "training_authority": False}
        for label in ("stdout", "stderr"):
            path = parent / (label + ".log")
            if path.is_file():
                failure[label] = {"sha256": sha(path), "bytes": path.stat().st_size}
        for filename in ("registration.json", "failed.json", "completed.json"):
            if (a.output / filename).is_file():
                failure[filename + "_sha256"] = sha(a.output / filename)
        write(parent / "FAILED.json", failure)
        raise


def configure_encoder_runtime(torch, expected):
    torch.set_num_threads(expected["torch_intraop_threads"])
    torch.set_num_interop_threads(expected["torch_interop_threads"])
    return check_runtime(observed_runtime(torch), expected)


def run(a):
    p = protocol(a.protocol, a.protocol_sha256, a.candidate)
    check_preflight_file(a.protocol.parent, p)
    require_runtime(p, "encoder", sys.executable)
    require_supervised_child(a, p)
    committed = public(a.repo, a.registration_ref)
    need(committed.get("schema") == "kws-r35-formal-registration-commitment-v1"
         and committed.get("registration_sha256") == a.registration_sha256
         and committed.get("protocol_sha256") == a.protocol_sha256
         and committed.get("candidate_model_sha256") == p["candidate_model_sha256"]
         and committed.get("training_authority") is False, "REGISTERED_ANONYMOUS_STAGE")
    size = ROLES[a.role]
    rows = manifest(a.manifest, a.manifest_sha256, size)
    need(a.phoneme_observer is not None, "ORIGINAL_RUNTIME_LOCK_REQUIRED")
    lock = a.phoneme_observer / "frozen-worker/phoneme.lock"
    need(sha(lock) == "1950d8b17d094f674d8579db983f20729c962c1e1690d046e64b02325a162ea2"
         and sha(Path(sys.executable).resolve()) ==
         "23bc148d2b48964b621c5561ff2b81c1d9c7b717967a7491efbf12f4304882b5",
         "ORIGINAL_R35_PYTHON_AND_RUNTIME_LOCK")
    expected = dict(line.strip().split("==", 1) for line in lock.read_text().splitlines()
                    if line.strip() and not line.startswith("#"))
    installed = {}
    for dist in metadata.distributions():
        name = re.sub(r"[-_.]+", "-", dist.metadata["Name"].lower())
        need(name not in installed, "DUPLICATE_RUNTIME_DISTRIBUTION")
        installed[name] = dist.version
    need(installed == expected, "EXACT_R35_RUNTIME_DISTRIBUTIONS")
    a.output.mkdir(mode=0o700, parents=False, exist_ok=False)
    attempted = returned = completed = 0
    try:
        write(a.output / "registration.json", {
            "schema": "kws-r35-formal-anonymous-stage-v1", "stage": a.stage, "role": a.role,
            "manifest_sha256": a.manifest_sha256, "frozen_readout_sha256": READOUT,
            "freeze_sha256": FREEZE, "runner_sha256": sha(__file__), "cutoffs": list(CUTS.values()),
            "rows": size, "protocol_sha256": a.protocol_sha256,
            "source_registration_sha256": a.registration_sha256,
            "registration_ref": a.registration_ref, "formal_g1": False,
            "training_authority": False, "source_labels_opened": False,
            "runtime_lock_sha256": sha(lock), "python_sha256": sha(Path(sys.executable).resolve()),
            "runtime_preflight_sha256": p["runtime_preflight_sha256"],
            "supervisor_started_sha256": a.supervisor_sha256,
            "encoder_runtime": runtime_spec(p, a.stage) if a.stage != "score" else None,
            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        })
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            os.environ[name] = "1"
        os.environ.update(BLAS_ENVIRONMENT)
        import numpy as np
        for folder in ("latent", "multilingual", "target_calibration"):
            sys.path.insert(0, str(a.candidate / folder))
        if a.stage == "score":
            need(a.english_features is not None and a.native_features is not None, "BOTH_ENCODERS_REQUIRED")
            features = []
            for directory, kind, channels in ((a.english_features, "english", 768),
                                               (a.native_features, "native", 1024)):
                receipt = read(directory / "completed.json")
                registration = read(directory / "registration.json")
                need(receipt["stage"] == kind
                     and receipt["attempted"] == receipt["returned"] == receipt["completed"] == size
                     and receipt["manifest_sha256"] == a.manifest_sha256
                     and registration["protocol_sha256"] == a.protocol_sha256
                     and registration["source_registration_sha256"] == a.registration_sha256
                     and registration["runner_sha256"] == sha(__file__), "COMPLETE_REGISTERED_ENCODER")
                need(sha(directory / "features.npz") == receipt["archive_sha256"], "FROZEN_FEATURE_ARCHIVE")
                loaded_sha = encoder_runtime_receipt(directory, kind, p, a.registration_sha256, a.protocol_sha256)
                supervised_stage(directory, p, a.registration_sha256, a.protocol_sha256)
                expected_runtime = runtime_spec(p, kind)
                with np.load(directory / "features.npz", allow_pickle=False) as z:
                    need(set(z.files) == {"ids", "features"}
                         and z["ids"].tolist() == [r["id"] for r in rows]
                         and z["features"].shape == (size, 3, 15, channels)
                         and z["features"].dtype == np.dtype("float32")
                         and np.isfinite(z["features"]).all(), "ANONYMOUS_FEATURE_TENSORS")
                    values = z["features"]
                for index, row in enumerate(rows):
                    name = row["id"]
                    original = directory / (name + ".npy")
                    began = read(directory / (name + ".started.json"))
                    first = read(directory / (name + ".forward-returned.json"))
                    need(began.get("model_loaded_sha256") == first.get("model_loaded_sha256") == loaded_sha,
                         "ENCODER_ROW_RUNTIME_JOIN")
                    check_runtime(began.get("observed_runtime"), expected_runtime)
                    check_runtime(first.get("observed_runtime"), expected_runtime)
                    need(sha(original) == read(directory / (name + ".returned.json"))["feature_sha256"],
                         "FEATURE_FIRST_RETURN_HASH")
                    with original.open("rb") as stream:
                        saved = np.load(stream, allow_pickle=False)
                    need(saved.dtype == values.dtype and saved.shape == values[index].shape
                         and saved.tobytes() == values[index].tobytes(), "ORIGINAL_NPY_ARCHIVE_JOIN")
                features.append(values)
            from adapter import predict
            from readout import load_model, NAMES
            need(tuple(CUTS) == NAMES, "UNCHANGED_READOUT_CLASS_ORDER")
            model = load_model(a.candidate / "multilingual/model.npz")
            predictions = []
            for index, row in enumerate(rows):
                write(a.output / (row["id"] + ".started.json"), {"pcm_sha256": row["pcm_sha256"], "attempt": 1})
                attempted += 1
                value = predict(model, np.array(list(CUTS.values())), features[0][index], features[1][index])
                returned += 1
                write(a.output / (row["id"] + ".returned.json"), value)
                completed += 1
                predictions.append({"id": row["id"], "pcm_sha256": row["pcm_sha256"], "result": value})
            write(a.output / "anonymous-predictions.json", {"rows": predictions})
            write(a.output / "completed.json", {"stage": "score", "manifest_sha256": a.manifest_sha256,
                  "attempted": attempted, "returned": returned, "completed": completed,
                  "prediction_sha256": sha(a.output / "anonymous-predictions.json"),
                  "source_labels_opened": False, "formal_g1": False, "training_authority": False})
            return
        import torch
        expected_runtime = runtime_spec(p, a.stage)
        configure_encoder_runtime(torch, expected_runtime)
        from encoder import load_encoder, encode as english_encode, read_pcm
        if a.stage == "english":
            need(a.english_weights is not None, "ENGLISH_ASSETS_REQUIRED")
            model = load_encoder(a.english_weights)
        else:
            need(a.weights is not None and a.phoneme_observer is not None, "ORIGINAL_PHONEME_REQUIRED")
            done = read(a.phoneme_observer / "COMPLETED.json")
            need(done["provider"] == "phoneme" and done["manifest_sha256"] == a.manifest_sha256
                 and done["attempted_forwards"] == done["returned_forwards"] == done["captures"] == size
                 and sha(a.phoneme_observer / "sealed.json") == done["sealed_sha256"], "ORIGINAL_PHONEME_BATCH")
            sealed = read(a.phoneme_observer / "sealed.json")["rows"]
            need([r["id"] for r in sealed] == [r["id"] for r in rows], "ORIGINAL_PHONEME_ROSTER")
            for row, seal in zip(rows, sealed, strict=True):
                path = a.phoneme_observer / (row["id"] + ".capture.json")
                capture = read(path)
                need(seal["input"] == capture["input"] == row["pcm_sha256"]
                     and sha(path) == seal["capture"]
                     and sha(a.phoneme_observer / (row["id"] + ".f32")) == capture["logits_sha256"],
                     "ORIGINAL_PHONEME_RETURN_BYTES")
            from encoder_xlsr import load_assets, encode as native_encode
            model, processor = load_assets(a.weights)
        loaded_runtime = observed_runtime(torch)
        write(a.output / "model-loaded.json", {
            "schema": "kws-r40-encoder-runtime-v1", "stage": a.stage,
            "torch": torch.__version__, "neural_audio_entries": 0,
            "protocol_sha256": a.protocol_sha256, "source_registration_sha256": a.registration_sha256,
            "runner_sha256": sha(__file__), "runtime_observed_after_model_load": True,
            "requested_runtime": expected_runtime, "observed_runtime": loaded_runtime})
        check_runtime(loaded_runtime, expected_runtime)
        loaded_sha = sha(a.output / "model-loaded.json")
        values, comparisons = [], []
        for row in rows:
            pcm = read_pcm(a.manifest.parent / (row["id"] + ".wav"))
            before_runtime = check_runtime(observed_runtime(torch), expected_runtime)
            write(a.output / (row["id"] + ".started.json"), {
                "pcm_sha256": row["pcm_sha256"], "attempt": 1,
                "model_loaded_sha256": loaded_sha, "observed_runtime": before_runtime})
            attempted += 1
            if a.stage == "english":
                h = english_encode(model, pcm)
                returned += 1
            else:
                h, z = native_encode(model, processor, pcm)
                returned += 1
            feature = a.output / (row["id"] + ".npy")
            with feature.open("xb") as stream:
                np.save(stream, h, allow_pickle=False); stream.flush(); os.fsync(stream.fileno())
            first = {"pcm_sha256": row["pcm_sha256"], "feature_sha256": sha(feature),
                     "model_loaded_sha256": loaded_sha, "observed_runtime": observed_runtime(torch)}
            if a.stage == "native":
                logits = a.output / (row["id"] + ".f32")
                with logits.open("xb") as stream:
                    stream.write(z.astype("<f4").tobytes()); stream.flush(); os.fsync(stream.fileno())
                first["logits_sha256"] = sha(logits)
            write(a.output / (row["id"] + ".forward-returned.json"), first)
            # Preserve the actual tensors and first-return record before checking
            # any post-forward runtime or numerical qualification.
            check_runtime(first["observed_runtime"], expected_runtime)
            need(h.shape == (3, 15, 768 if a.stage == "english" else 1024)
                 and h.dtype == np.dtype("float32") and np.isfinite(h).all(), "FROZEN_ENCODER_TENSOR")
            if a.stage == "native":
                original = np.fromfile(a.phoneme_observer / (row["id"] + ".f32"), "<f4").reshape(-1, 392)
                need(z.shape == original.shape, "ORIGINAL_NATIVE_FRAME_GEOMETRY")
                delta = np.abs(z.astype("d") - original.astype("d"))
                comparison = {"id": row["id"], "exact": z.astype("<f4").tobytes() == original.tobytes(),
                    "maximum_absolute_error": float(delta.max()), "mean_absolute_error": float(delta.mean()),
                    "argmax_agreement": float(np.mean(z.argmax(1) == original.argmax(1)))}
                write(a.output / (row["id"] + ".comparison.json"), comparison)
                need(comparison["maximum_absolute_error"] <= .001
                     and comparison["mean_absolute_error"] <= .0001
                     and comparison["argmax_agreement"] >= .999, "ORIGINAL_FROZEN_NATIVE_TOLERANCE")
                comparisons.append(comparison)
            write(a.output / (row["id"] + ".returned.json"), {
                "pcm_sha256": row["pcm_sha256"], "feature_sha256": sha(feature)})
            completed += 1
            values.append(h)
        with (a.output / "features.npz").open("xb") as stream:
            np.savez(stream, ids=np.array([r["id"] for r in rows]), features=np.stack(values))
            stream.flush(); os.fsync(stream.fileno())
        write(a.output / "completed.json", {"stage": a.stage, "manifest_sha256": a.manifest_sha256,
            "attempted": attempted, "returned": returned, "completed": completed,
            "archive_sha256": sha(a.output / "features.npz"), "native_observer_comparisons": comparisons,
            "model_loaded_sha256": loaded_sha,
            "observed_runtime": check_runtime(observed_runtime(torch), expected_runtime),
            "formal_g1": False, "training_authority": False})
    except BaseException as exc:
        write(a.output / "failed.json", {"stage": a.stage, "attempted": attempted, "returned": returned,
            "completed": completed, "error_type": type(exc).__name__, "error": str(exc),
            "traceback": traceback.format_exc(), "retry_authority": False,
            "formal_g1": False, "training_authority": False})
        raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("english", "native", "score"))
    p.add_argument("--role", choices=tuple(ROLES), required=True)
    for name in ("protocol", "candidate", "manifest", "output", "repo"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("protocol-sha256", "manifest-sha256", "registration-sha256", "registration-ref"):
        p.add_argument("--" + name, required=True)
    for name in ("weights", "english-weights", "phoneme-observer", "english-features", "native-features"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--supervisor-receipt", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--supervisor-sha256", help=argparse.SUPPRESS)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if args.supervisor_receipt is None:
        need(args.supervisor_sha256 is None, "INCOMPLETE_STAGE_SUPERVISOR_RECEIPT")
        supervise(args)
    else:
        run(args)
