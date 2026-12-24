"""Versioned scored G5 replay: one native acoustic pass, full decoder replay per point.

Historical v1 requests, KWV7BND1 bindings, and greedy callback files are not
accepted here. Source admission remains a separate responsibility: this
program cannot turn an exploration snapshot into a qualified data source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g5_metrics as metrics
import g5_native_replay as legacy
import v7_ctc_scored as scored
import v7_device_binding_scored as binding

SCHEMA = "english-kws-v7-native-g5-input-v2"
SCOPED_SCHEMA = "english-kws-v7-native-g5-input-v3"
NATIVE_COMPLETED_SCHEMA = "english-kws-v7-native-completed-v1"
file_sha = legacy.file_sha


def verify_runtime_scope(plan, artifact, candidate=None):
    scope = metrics.runtime_scope(plan)
    schema = SCOPED_SCHEMA if scope is not None else SCHEMA
    metrics.require(artifact.get("schema") == schema, "G5 replay runtime schema differs from design")
    if scope is not None:
        keys = metrics.RUNTIME_SCOPE_SHARED if candidate is not None else ("runner_sha256",)
        metrics.require(all(artifact.get(k) == scope[k] for k in keys)
                        and (candidate is None or artifact.get("model_manifest_sha256") ==
                             scope["model_manifest_sha256"][candidate]),
                        "G5 replay runtime identity differs from design")
    return scope


def frozen_points(request, model, candidate):
    points = request["parameters"]
    metrics.require(isinstance(points, list) and points and
                    len({scored.point_parameters(p) for p in points}) == len(points), "scored decoder grid")
    metrics.require(request["stage"] in ("calibration", "locked"), "invalid scored replay stage")
    if request["stage"] == "locked":
        lock = request["calibration_lock"]
        expected = dict(**points[0], schema=scored.POINT_SCHEMA,
                        candidate_id=binding.CANDIDATES[candidate][0], pack_sha256=model["pack_sha256"])
        metrics.require(len(points) == 1 and lock["ready"] and metrics.digest(lock) == request["calibration_lock_sha256"]
                        and lock["working_points"][candidate] == expected, "scored point changed after calibration")
    return points


def inspect_frames(path, points, sample_count, keyword_id):
    expected = 1 + (sample_count - legacy.FRAME_SAMPLES) // legacy.HOP
    metrics.require(expected > 0 and path.stat().st_size == expected * legacy.LOGITS.size,
                    "native frame count disagrees with the PCM clock")
    decoders = [scored.Decoder(p, keyword_id) for p in points]
    events = [[] for _ in points]
    frame = 0
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(legacy.LOGITS.size * 4096), b""):
            for logits in legacy.LOGITS.iter_unpack(chunk):
                clock = legacy.FRAME_SAMPLES + legacy.HOP * frame
                for decoder, sequence in zip(decoders, events):
                    event = decoder.push(logits, clock)
                    if event["detected"]:
                        sequence.append(dict(frame=frame, **event))
                frame += 1
    return events


def check_callbacks(path, expected):
    actual = []
    for line in path.read_text("ascii").splitlines():
        fields = line.split("\t")
        metrics.require(len(fields) == 7, "scored callback columns")
        keyword, frame, clock = map(int, fields[:3])
        score, margin = map(float, fields[3:5])
        frames, first = map(int, fields[5:])
        metrics.require(math.isfinite(score) and math.isfinite(margin), "nonfinite callback score")
        actual.append((keyword, frame, clock, score, margin, frames, first))
    metrics.require(len(actual) == len(expected), "scored callback count differs")
    for row, event in zip(actual, expected):
        metrics.require((row[0], row[1], row[2], row[5], row[6]) ==
                        (event["keyword_id"], event["frame"], event["available_after_sample"],
                         event["window_frames"], event["window_first_frame_sample"]),
                        "native scored event clock or identity differs")
        metrics.require(math.isclose(row[3], event["score"], rel_tol=1e-11, abs_tol=1e-11) and
                        math.isclose(row[4], event["complete_margin"], rel_tol=1e-11, abs_tol=1e-11),
                        "native and independent scored likelihoods differ")


def expected_record(candidate, point, pack_hash, frontend, firmware):
    scored.point_parameters(point)
    return binding.RECORD.pack(b"KWV7S001", binding.CANDIDATES[candidate][1],
                              point["min_window_frames"], point["max_window_frames"], point["cooldown_samples"],
                              point["score_threshold"], point["min_complete_margin"],
                              binding.hex_digest(pack_hash), binding.hex_digest(frontend), binding.hex_digest(firmware))


def snapshot_runner(runner, target, pin):
    # Read from one opened regular file; execute only the checked private copy.
    with os.fdopen(os.open(runner, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)), "rb") as original:
        info = os.fstat(original.fileno())
        metrics.require(stat.S_ISREG(info.st_mode) and info.st_size > 0 and info.st_mode & 0o111,
                        "scoped replay runner must be a regular executable")
        with target.open("xb") as snapshot:
            shutil.copyfileobj(original, snapshot)
    metrics.require(file_sha(target) == pin, "scoped replay executable snapshot differs")
    target.chmod(0o500)
    return target


def fsync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_scoped_receipt(output, temporary, name, receipt):
    staged = temporary / name
    with staged.open("x", encoding="utf-8") as target:
        json.dump(receipt, target, sort_keys=True, separators=(",", ":"), allow_nan=False)
        target.write("\n")
        target.flush()
        os.fsync(target.fileno())
    # Atomic, no overwrite; both paths are inside one output filesystem.
    os.link(staged, output / name)
    fsync_directory(output)
    fsync_directory(output.parent)


def native_completed(output, temporary, journal, logits, callbacks):
    # Flush the original receipts and hash both raw outputs before exposing
    # the marker. Hash the same file descriptor that was flushed.
    identities = {}
    for path in (logits, callbacks):
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as artifact:
            info = os.fstat(artifact.fileno())
            metrics.require(stat.S_ISREG(info.st_mode), "native output must be a regular file")
            os.fsync(artifact.fileno())
            h, size = hashlib.sha256(), 0
            for block in iter(lambda: artifact.read(1024 * 1024), b""):
                h.update(block)
                size += len(block)
            metrics.require(size == info.st_size, "native output size changed")
            identities[path.name] = dict(bytes=size, sha256=h.hexdigest())
    for name in ("request.json", "model-manifest.json", "scored-working-point.binding", "started.json"):
        with (output / name).open("rb") as record:
            os.fsync(record.fileno())
    publish_scoped_receipt(output, temporary, "native-completed.json",
                           dict(schema=NATIVE_COMPLETED_SCHEMA, state="pending_validation",
                                native_exit_status=0, original_start=journal, outputs=identities))
    return identities


def started_evidence(request, request_sha, candidate, model, binding_sha):
    return dict(schema=request["schema"], input_sha256=request_sha, candidate=candidate,
                pack_sha256=model["pack_sha256"], pcm_sha256=request["pcm_sha256"],
                runner_sha256=request["runner_sha256"], binding_sha256=binding_sha,
                frontend_sha256=request["frontend_sha256"], firmware_sha256=request["firmware_sha256"],
                model_manifest_sha256=request["model_manifest_sha256"],
                **{field: model[field] for field in binding.PROVENANCE_FIELDS})


def run(request, request_sha, plan, candidate, pack, manifest, runner, source, output, raw_request=None):
    if raw_request is None:
        raw_request = json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    metrics.require(hashlib.sha256(raw_request).hexdigest() == request_sha and json.loads(raw_request) == request,
                    "original scored replay request changed")
    scope = verify_runtime_scope(plan, request, candidate)
    legacy.verify_trial(request, plan, candidate)
    if request["stage"] == "locked":
        metrics.require(request["calibration_lock"].get("runtime_scope") == scope,
                        "G5 runtime scope changed after calibration")
    metrics.require(metrics.hash_id(request_sha) and
                    (scope is not None or file_sha(runner) == request["runner_sha256"]),
                    "scored replay or executable identity")
    timeout = request["timeout_seconds"]
    metrics.require(type(timeout) is int and 1 <= timeout <= 86400, "register a bounded native replay timeout")
    model_raw = manifest.read_bytes()
    metrics.require(hashlib.sha256(model_raw).hexdigest() == request["model_manifest_sha256"], "model manifest bytes changed")
    model = json.loads(model_raw)
    binding.validate_manifest(model)
    metrics.require(model["candidate"] == candidate and model["pack_sha256"] == request["pack_sha256"] and
                    model["candidate_manifest_sha256"] == request["source_candidate_manifest_sha256"] and
                    metrics.hash_id(model["candidate_manifest_sha256"]) and
                    model["candidate_manifest_sha256"] != "0" * 64, "real candidate snapshot binding required")
    points = frozen_points(request, model, candidate)
    candidate_id, keyword_id = binding.CANDIDATES[candidate]
    pack_raw = pack.read_bytes()
    point = dict(**points[0], candidate_id=candidate_id, pack_sha256=model["pack_sha256"], schema=scored.POINT_SCHEMA)
    record = binding.encode(pack_raw, model, point, request["frontend_sha256"], request["firmware_sha256"])
    samples = request["samples"]
    metrics.require(metrics.exact_int(samples, legacy.FRAME_SAMPLES), "no complete native frame")
    output.mkdir(parents=True, exist_ok=False)
    journal = started_evidence(request, request_sha, candidate, model, hashlib.sha256(record).hexdigest())
    with tempfile.TemporaryDirectory(dir=output) as folder:
        temporary = Path(folder)
        executable = (snapshot_runner(runner, temporary / "checked-runner", request["runner_sha256"])
                      if scope is not None else runner)
        checked_pack = temporary / "checked.kwv7"
        checked_pack.write_bytes(pack_raw)
        pcm = temporary / "input.pcm"
        legacy.transfer_pcm(source, pcm, request["format"], samples, request["pcm_sha256"])
        record_path = output / "scored-working-point.binding"
        record_path.write_bytes(record)
        logits = output / "native-logits.f32"
        callbacks = output / "native-scored-events.tsv"
        (output / "request.json").write_bytes(raw_request)
        (output / "model-manifest.json").write_bytes(model_raw)
        (output / "started.json").write_text(json.dumps(journal, sort_keys=True) + "\n")
        subprocess.run([executable.resolve(), record_path, file_sha(record_path), request["frontend_sha256"],
                        request["firmware_sha256"], checked_pack, pcm, str(keyword_id), logits, callbacks],
                       check=True, timeout=timeout)
        completed = native_completed(output, temporary, journal, logits, callbacks) if scope is not None else None
        sequences = inspect_frames(logits, points, samples, keyword_id)
        check_callbacks(callbacks, sequences[0])
        logits_hash, callbacks_hash = file_sha(logits), file_sha(callbacks)
        if completed is not None:
            metrics.require(completed[logits.name]["sha256"] == logits_hash and
                            completed[callbacks.name]["sha256"] == callbacks_hash,
                            "native output changed after checkpoint")
        result = dict(**journal, stage=request["stage"], trial_id=request["trial_id"],
                      design_sha256=request["design_sha256"], samples=samples, native_forwards=1,
                      native_logits_sha256=logits_hash, native_events_sha256=callbacks_hash,
                      frames=logits.stat().st_size // legacy.LOGITS.size,
                      points=[dict(parameters=p, event_samples=[e["available_after_sample"] for e in seq])
                              for p, seq in zip(points, sequences)])
        if scope is not None:
            publish_scoped_receipt(output, temporary, "returned.json", result)
        else:
            with (output / "returned.json").open("x") as target:
                json.dump(result, target, sort_keys=True, separators=(",", ":"), allow_nan=False)
                target.write("\n")
    return result


def verify_pending(root, design, design_file_sha, request_sha, checkpoint_sha):
    """Diagnostic only. Never execute native code or write an authoritative return."""
    root = root.resolve(strict=True)
    metrics.require(root.is_dir() and not os.path.lexists(root / "returned.json"), "evidence is not pending")
    plan = metrics.read_pinned(design, design_file_sha)
    metrics.require(isinstance(plan, dict), "pending design must be a JSON object")
    scope = metrics.runtime_scope(plan)
    metrics.require(scope is not None, "pending verification requires scoped v3")
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder)

        def snapshot(name, pin, size=None):
            metrics.require(metrics.hash_id(pin), f"invalid independent hash for {name}")
            path = scratch / name
            fd = os.open(root / name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as source:
                info = os.fstat(source.fileno())
                metrics.require(stat.S_ISREG(info.st_mode) and (size is None or
                                metrics.exact_int(size) and info.st_size == size),
                                f"invalid size or nonregular pending artifact: {name}")
                with path.open("xb") as target:
                    shutil.copyfileobj(source, target)
            metrics.require((size is None or path.stat().st_size == size) and file_sha(path) == pin,
                            f"pending artifact digest differs: {name}")
            return path

        checkpoint = json.loads(snapshot("native-completed.json", checkpoint_sha).read_bytes())
        metrics.require(isinstance(checkpoint, dict) and
                        set(checkpoint) == {"schema", "state", "native_exit_status", "original_start", "outputs"}
                        and checkpoint["schema"] == NATIVE_COMPLETED_SCHEMA
                        and checkpoint["state"] == "pending_validation"
                        and type(checkpoint["native_exit_status"]) is int and checkpoint["native_exit_status"] == 0,
                        "not a completed scoped native checkpoint")
        request = json.loads(snapshot("request.json", request_sha).read_bytes())
        metrics.require(isinstance(request, dict), "pending request must be a JSON object")
        start = checkpoint["original_start"]
        metrics.require(isinstance(start, dict), "pending original start must be a JSON object")
        timeout = request.get("timeout_seconds")
        metrics.require(type(timeout) is int and 1 <= timeout <= 86400,
                        "register a bounded native replay timeout")
        metrics.require(request.get("format") in ("wav", "s16le-16k-mono"),
                        "supply mono 16 kHz signed int16 PCM")
        candidate = start["candidate"]
        metrics.require(candidate in binding.CANDIDATES, "wrong pending candidate")
        verify_runtime_scope(plan, request, candidate)
        legacy.verify_trial(request, plan, candidate)
        if request["stage"] == "locked":
            metrics.require(request["calibration_lock"].get("runtime_scope") == scope,
                            "G5 runtime scope changed after calibration")
        manifest = snapshot("model-manifest.json", request["model_manifest_sha256"])
        model = json.loads(manifest.read_bytes())
        metrics.require(isinstance(model, dict), "pending model manifest must be a JSON object")
        binding.validate_manifest(model)
        metrics.require(model["candidate"] == candidate and model["pack_sha256"] == request["pack_sha256"]
                        and model["candidate_manifest_sha256"] == request["source_candidate_manifest_sha256"]
                        and metrics.hash_id(request["pcm_sha256"]) and
                        metrics.exact_int(request["samples"], legacy.FRAME_SAMPLES),
                        "pending model, PCM declaration or request identity differs")
        points = frozen_points(request, model, candidate)
        record = expected_record(candidate, points[0], model["pack_sha256"],
                                 request["frontend_sha256"], request["firmware_sha256"])
        record_sha = hashlib.sha256(record).hexdigest()
        snapshot("scored-working-point.binding", record_sha, len(record))
        expected = started_evidence(request, request_sha, candidate, model, record_sha)
        metrics.require(start == expected, "pending checkpoint start identity differs")
        started = (json.dumps(expected, sort_keys=True) + "\n").encode()
        snapshot("started.json", hashlib.sha256(started).hexdigest(), len(started))

        names = ("native-logits.f32", "native-scored-events.tsv")
        metrics.require(isinstance(checkpoint["outputs"], dict) and set(checkpoint["outputs"]) == set(names),
                        "pending checkpoint outputs missing or changed")
        files = []
        for name in names:
            identity = checkpoint["outputs"][name]
            metrics.require(isinstance(identity, dict) and set(identity) == {"bytes", "sha256"}
                            and metrics.exact_int(identity["bytes"]), "invalid pending artifact identity")
            files.append(snapshot(name, identity["sha256"], identity["bytes"]))
        logits, callbacks = files
        events = inspect_frames(logits, points, request["samples"], binding.CANDIDATES[candidate][1])
        check_callbacks(callbacks, events[0])
        metrics.require(not os.path.lexists(root / "returned.json"), "evidence is no longer pending")
        return dict(schema="english-kws-v7-pending-diagnostic-v1", state="verified_pending_only",
                    candidate=candidate, stage=request["stage"], trial_id=request["trial_id"],
                    design_file_sha256=design_file_sha, design_sha256=metrics.digest(plan),
                    request_sha256=request_sha, checkpoint_sha256=checkpoint_sha,
                    frames=logits.stat().st_size // legacy.LOGITS.size,
                    point_event_counts=[len(seq) for seq in events], new_native_forwards=0,
                    authoritative_return_written=False, promotion_allowed=False)


def assemble(plan, audio, index, root, rate_review=None):
    stage = plan["stage"]
    scope = verify_runtime_scope(plan, index)
    metrics.require(stage in ("calibration", "locked") and
                    index["stage"] == stage and index["design_sha256"] == metrics.digest(plan) and
                    index["packs"] == plan["packs"], "scored archive/design identity")
    phrases, sessions = metrics.cells(plan, stage)
    metrics.require(set(index["trials"]) == set(metrics.TARGETS) and set(audio) == set(phrases), "incomplete roster")
    receipts = dict(stage=stage, design_sha256=metrics.digest(plan), packs=plan["packs"], audio=audio, replays={})
    if scope is not None:
        receipts["runtime_scope"] = scope
    metrics.validate_trace(plan, receipts, stage)
    for candidate in metrics.TARGETS:
        if stage == "calibration":
            points = plan["grid"]
        else:
            lock = index["calibration_lock"]
            metrics.require(lock.get("runtime_scope") == scope, "G5 runtime scope changed after calibration")
            metrics.require(lock["ready"] and metrics.digest(lock) == plan["calibration_lock_sha256"], "changed lock")
            point = lock["working_points"][candidate]
            metrics.require(point["schema"] == scored.POINT_SCHEMA and point["pack_sha256"] == plan["packs"][candidate]
                            and point["candidate_id"] == binding.CANDIDATES[candidate][0], "wrong scored model point")
            points = [scored.parameters_from_working_point(point)]
        for p in points:
            scored.point_parameters(p)
        runs = [dict(parameters=p, phrases={}, sessions={}) for p in points]
        trials = index["trials"][candidate]
        metrics.require(set(trials) == set(phrases) | set(sessions), "missing planned trial")
        for ident, loc in trials.items():
            phrase = ident in phrases
            if phrase and audio[ident]["generation"] == "failed":
                metrics.require(loc is None, "failed generation has a replay")
                for rec in runs:
                    rec["phrases"][ident] = None
                continue
            samples = audio[ident]["samples"] if phrase else sessions[ident]["samples"]
            pcm_hash = audio[ident]["pcm_sha256"] if phrase else sessions[ident]["mother_sha256"]
            folder = (root / loc["directory"]).resolve()
            metrics.require(folder.is_relative_to(root.resolve()) and folder.is_dir(), "invalid evidence folder")
            doc = metrics.read_pinned(folder / "returned.json", loc["returned_sha256"])
            request = metrics.read_pinned(folder / "request.json", loc["request_sha256"])
            verify_runtime_scope(plan, request, candidate)
            model = metrics.read_pinned(folder / "model-manifest.json", request["model_manifest_sha256"])
            binding.validate_manifest(model)
            started = json.loads((folder / "started.json").read_bytes())
            legacy.verify_trial(request, plan, candidate)
            metrics.require(request["schema"] == doc["schema"] == started["schema"] and
                            request["parameters"] == points and request["samples"] == samples and
                            request["pcm_sha256"] == pcm_hash and request["trial_id"] == ident and
                            request["runner_sha256"] == index["runner_sha256"], "changed original scored request")
            metrics.require(model["candidate"] == candidate and model["pack_sha256"] == plan["packs"][candidate]
                            and model["candidate_manifest_sha256"] == request["source_candidate_manifest_sha256"] and
                            doc["model_manifest_sha256"] == request["model_manifest_sha256"] and
                            all(doc[field] == model[field] for field in binding.PROVENANCE_FIELDS),
                            "scored replay model/source provenance changed")
            if stage == "locked":
                metrics.require(request["calibration_lock"] == index["calibration_lock"], "original lock changed")
            record = (folder / "scored-working-point.binding").read_bytes()
            metrics.require(record == expected_record(candidate, points[0], plan["packs"][candidate],
                            request["frontend_sha256"], request["firmware_sha256"]) and
                            hashlib.sha256(record).hexdigest() == doc["binding_sha256"], "scored binding changed")
            metrics.require(all(doc[k] == started[k] for k in journal_fields()) and
                            doc["input_sha256"] == loc["request_sha256"] and doc["candidate"] == candidate and
                            doc["pack_sha256"] == plan["packs"][candidate] and doc["samples"] == samples and
                            doc["pcm_sha256"] == pcm_hash and doc["runner_sha256"] == index["runner_sha256"] and
                            doc["frontend_sha256"] == request["frontend_sha256"] and
                            doc["firmware_sha256"] == request["firmware_sha256"] and
                            doc["stage"] == stage and doc["trial_id"] == ident and
                            doc["design_sha256"] == metrics.digest(plan) and doc["native_forwards"] == 1,
                            "scored native start/return identity changed")
            logits, callbacks = folder / "native-logits.f32", folder / "native-scored-events.tsv"
            metrics.require(file_sha(logits) == doc["native_logits_sha256"] and
                            file_sha(callbacks) == doc["native_events_sha256"], "scored evidence hash changed")
            events = inspect_frames(logits, points, samples, binding.CANDIDATES[candidate][1])
            check_callbacks(callbacks, events[0])
            metrics.require(doc["frames"] == logits.stat().st_size // legacy.LOGITS.size and
                            len(doc["points"]) == len(points), "scored frame or point count")
            for j, (point, seq) in enumerate(zip(points, events)):
                clocks = [e["available_after_sample"] for e in seq]
                metrics.require(doc["points"][j] == dict(parameters=point, event_samples=clocks), "stored score events differ")
                runs[j]["phrases" if phrase else "sessions"][ident] = clocks if phrase else len(clocks)
        receipts["replays"][candidate] = runs
    if stage == "locked":
        metrics.require(isinstance(rate_review, dict) and set(rate_review) == set(metrics.TARGETS), "rate review required")
        receipts["rate_assessment"] = rate_review
    return receipts


def journal_fields():
    return ("schema", "input_sha256", "candidate", "pack_sha256", "pcm_sha256", "runner_sha256",
            "binding_sha256", "frontend_sha256", "firmware_sha256", "model_manifest_sha256", *binding.PROVENANCE_FIELDS)


def main():
    if sys.argv[1:2] == ["verify-pending"]:
        parser = argparse.ArgumentParser(description="Verify a pinned pending v3 trial without running native code.")
        parser.add_argument("--bundle", type=Path, required=True)
        parser.add_argument("--design", type=Path, required=True)
        for name in ("design", "request", "checkpoint"):
            parser.add_argument("--" + name + "-sha256", required=True)
        a = parser.parse_args(sys.argv[2:])
        try:
            result = verify_pending(a.bundle, a.design, a.design_sha256, a.request_sha256, a.checkpoint_sha256)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.exit(2, f"Pending verification refused: {exc}\n")
        print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))
        return
    if sys.argv[1:2] == ["assemble"]:
        parser = argparse.ArgumentParser(description="Recompute scored G5 events from original native artifacts.")
        for name in ("design", "audio-outcomes", "index"):
            parser.add_argument("--" + name, required=True, type=Path)
            parser.add_argument("--" + name + "-sha256", required=True)
        parser.add_argument("--root", required=True, type=Path)
        parser.add_argument("--output", required=True, type=Path)
        parser.add_argument("--rate-review", type=Path)
        parser.add_argument("--rate-review-sha256")
        a = parser.parse_args(sys.argv[2:])
        result = assemble(metrics.read_pinned(a.design, a.design_sha256),
                          metrics.read_pinned(a.audio_outcomes, a.audio_outcomes_sha256),
                          metrics.read_pinned(a.index, a.index_sha256), a.root,
                          metrics.read_pinned(a.rate_review, a.rate_review_sha256) if a.rate_review else None)
        with a.output.open("x") as stream:
            json.dump(result, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "design", "pack", "model-manifest", "runner", "audio", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--design-sha256", required=True)
    parser.add_argument("--candidate", choices=tuple(binding.CANDIDATES), required=True)
    a = parser.parse_args()
    run(metrics.read_pinned(a.request, a.request_sha256), a.request_sha256,
        metrics.read_pinned(a.design, a.design_sha256), a.candidate, a.pack, a.model_manifest,
        a.runner, a.audio, a.output, a.request.read_bytes())


if __name__ == "__main__":
    main()
