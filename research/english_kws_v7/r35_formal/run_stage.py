"""One bounded anonymous encoder/readout pass with unchanged R35 model bytes."""
import argparse
import datetime
from importlib import metadata
import os
from pathlib import Path
import re
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CUTS, FREEZE, READOUT, ROLES, manifest, need, protocol, public,
                    read, sha, write)


def run(a):
    p = protocol(a.protocol, a.protocol_sha256, a.candidate)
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
            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        })
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            os.environ[name] = "1"
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = "1"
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
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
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
        write(a.output / "model-loaded.json", {"stage": a.stage, "torch": torch.__version__, "neural_audio_entries": 0})
        values, comparisons = [], []
        for row in rows:
            pcm = read_pcm(a.manifest.parent / (row["id"] + ".wav"))
            write(a.output / (row["id"] + ".started.json"), {"pcm_sha256": row["pcm_sha256"], "attempt": 1})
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
            first = {"pcm_sha256": row["pcm_sha256"], "feature_sha256": sha(feature)}
            if a.stage == "native":
                logits = a.output / (row["id"] + ".f32")
                with logits.open("xb") as stream:
                    stream.write(z.astype("<f4").tobytes()); stream.flush(); os.fsync(stream.fileno())
                first["logits_sha256"] = sha(logits)
            write(a.output / (row["id"] + ".forward-returned.json"), first)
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
    return p


if __name__ == "__main__":
    run(parser().parse_args())
