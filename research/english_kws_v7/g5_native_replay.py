"""Replay one sealed PCM once per candidate and apply each preregistered decoder point."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import wave

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g5_metrics as metrics
import v7_device_binding as binding

FRAME_SAMPLES = 512
HOP = 160
LOGITS = struct.Struct("<4f")


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class Decoder:
    """Standard greedy CTC with the gap and cooldown specified in 16 kHz samples."""
    def __init__(self, point):
        self.gap, self.cooldown = metrics.point_parameters(point)
        self.previous = 0
        self.progress = 0
        self.last_progress = 0
        self.next_allowed = 0
        self.events = []

    def push(self, token, frame, clock):
        if self.progress and clock - self.last_progress > self.gap:
            self.progress = 0
        if clock < self.next_allowed:
            self.progress = 0
            self.previous = token
            return
        if token == self.previous:
            return
        self.previous = token
        if token == 0:
            return
        if token == 1:
            self.progress = 1
        elif token == self.progress + 1 and self.progress:
            self.progress += 1
        else:
            self.progress = 0
        if self.progress:
            self.last_progress = clock
        if self.progress == 3:
            self.events.append((frame, clock))
            self.progress = 0
            self.next_allowed = clock + self.cooldown


def transfer_pcm(source, output, kind, expected_samples, expected_hash):
    if kind == "wav":
        with wave.open(str(source), "rb") as w, output.open("xb") as target:
            metrics.require((w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getcomptype(), w.getnframes())
                            == (16000, 1, 2, "NONE", expected_samples), "PCM format or sample count changed")
            while data := w.readframes(524288):
                target.write(data)
    else:
        metrics.require(kind == "s16le-16k-mono", "supply mono 16 kHz signed int16 PCM")
        with source.open("rb") as stream, output.open("xb") as target:
            shutil.copyfileobj(stream, target)
    metrics.require(output.stat().st_size == 2 * expected_samples and file_sha(output) == expected_hash,
                    "decoded PCM differs from the source commitment")


def frozen_points(request, model, candidate):
    points = request["parameters"]
    stage = request["stage"]
    metrics.require(stage in ("calibration", "locked") and isinstance(points, list) and points
                    and len({metrics.point_parameters(p) for p in points}) == len(points), "decoder grid")
    candidate_id, _ = binding.CANDIDATES[candidate]
    if stage == "locked":
        lock = request["calibration_lock"]
        metrics.require(len(points) == 1 and lock["ready"] and metrics.digest(lock) == request["calibration_lock_sha256"]
                        and lock["working_points"][candidate] ==
                        dict(**points[0], candidate_id=candidate_id, pack_sha256=model["pack_sha256"],
                             schema="english-kws-v7-frozen-working-point-v1"), "point changed after calibration")
    return points


def inspect_frames(path, points, sample_count):
    expected = 1 + (sample_count - FRAME_SAMPLES) // HOP
    metrics.require(expected > 0 and path.stat().st_size == expected * LOGITS.size,
                    "native frame count disagrees with the input sample clock")
    decoders = [Decoder(point) for point in points]
    with path.open("rb") as stream:
        frame = 0
        for chunk in iter(lambda: stream.read(LOGITS.size * 4096), b""):
            for logits in LOGITS.iter_unpack(chunk):
                metrics.require(all(math.isfinite(x) for x in logits), "non-finite native logits")
                token = max(range(4), key=logits.__getitem__)
                clock = FRAME_SAMPLES + frame * HOP
                for decoder in decoders:
                    decoder.push(token, frame, clock)
                frame += 1
    return [decoder.events for decoder in decoders]


def verify_trial(request, plan, candidate):
    stage = request["stage"]
    metrics.require(stage == plan["stage"] and metrics.digest(plan) == request["design_sha256"]
                    and plan["packs"][candidate] == request["pack_sha256"], "design or candidate mismatch")
    phrases, sessions = metrics.cells(plan, stage)
    trial = request["trial_id"]
    metrics.require((trial in phrases) != (trial in sessions), "unregistered or ambiguous trial")
    if trial in sessions:
        metrics.require(sessions[trial]["mother_sha256"] == request["pcm_sha256"] and
                        sessions[trial]["samples"] == request["samples"], "negative mother mismatch")
    if stage == "calibration":
        metrics.require(plan["grid"] == request["parameters"], "registered grid or order changed")
    else:
        metrics.require(plan["calibration_lock_sha256"] == request["calibration_lock_sha256"],
                        "registered operating point lock changed")


def run(request, request_sha, plan, candidate, pack, manifest, runner, source, output, raw_request=None):
    if raw_request is None:
        raw_request = json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    metrics.require(hashlib.sha256(raw_request).hexdigest() == request_sha and json.loads(raw_request) == request,
                    "original replay request changed")
    verify_trial(request, plan, candidate)
    metrics.require(request["schema"] == "english-kws-v7-native-g5-input-v1"
                    and metrics.hash_id(request_sha) and metrics.hash_id(request["design_sha256"])
                    and file_sha(runner) == request["runner_sha256"], "research design or executable identity")
    model = metrics.read_pinned(manifest, request["model_manifest_sha256"])
    metrics.require(model["candidate"] == candidate and model["pack_sha256"] == request["pack_sha256"]
                    and model["candidate_manifest_sha256"] == request["source_candidate_manifest_sha256"]
                    and metrics.hash_id(model["candidate_manifest_sha256"]), "candidate snapshot binding")
    points = frozen_points(request, model, candidate)
    candidate_id, keyword_id = binding.CANDIDATES[candidate]
    pack_raw = pack.read_bytes()
    point = dict(**points[0], candidate_id=candidate_id, pack_sha256=model["pack_sha256"],
                 schema="english-kws-v7-frozen-working-point-v1")
    record = binding.encode(pack_raw, model, point, request["frontend_sha256"], request["firmware_sha256"])
    n = request["samples"]
    metrics.require(metrics.exact_int(n, FRAME_SAMPLES), "insufficient PCM for one native frame")
    output.mkdir(parents=True, exist_ok=False)
    # An interrupted or failed actual forward remains visible. Reuse of this trial directory is refused.
    journal = dict(input_sha256=request_sha, pack_sha256=model["pack_sha256"], candidate=candidate,
                   pcm_sha256=request["pcm_sha256"], runner_sha256=request["runner_sha256"],
                   binding_sha256=hashlib.sha256(record).hexdigest(), frontend_sha256=request["frontend_sha256"],
                   firmware_sha256=request["firmware_sha256"])
    with tempfile.TemporaryDirectory(dir=output) as temp:
        temp = Path(temp)
        checked_pack = temp / "checked.kwv7"
        checked_pack.write_bytes(pack_raw)
        pcm = temp / "input.pcm"
        transfer_pcm(source, pcm, request["format"], n, request["pcm_sha256"])
        binding_file = output / "working-point.binding"
        binding_file.write_bytes(record)
        logits = output / "native-logits.f32"
        native_events = output / "native-events.tsv"
        (output / "request.json").write_bytes(raw_request)
        (output / "started.json").write_text(json.dumps(journal, sort_keys=True) + "\n")
        subprocess.run([runner.resolve(), "--frozen", binding_file, file_sha(binding_file),
                        request["frontend_sha256"], request["firmware_sha256"], checked_pack, pcm,
                        str(keyword_id), logits, native_events], check=True)
        sequences = inspect_frames(logits, points, n)
        expected = [(keyword_id, frame, sample) for frame, sample in sequences[0]]
        actual = [tuple(map(int, line.split("\t"))) for line in native_events.read_text("ascii").splitlines()]
        metrics.require(actual == expected, "independent decoder and native binding callback disagree")
        result = dict(**journal, stage=request["stage"], trial_id=request["trial_id"],
                      design_sha256=request["design_sha256"], samples=n, native_forwards=1,
                      native_logits_sha256=file_sha(logits), native_events_sha256=file_sha(native_events),
                      frames=logits.stat().st_size // LOGITS.size,
                      points=[dict(parameters=p, event_samples=[s for _, s in seq])
                              for p, seq in zip(points, sequences)])
        with (output / "returned.json").open("x") as stream:
            json.dump(result, stream, separators=(",", ":"), sort_keys=True, allow_nan=False)
            stream.write("\n")
    return result



def assemble(plan, audio, index, root, rate_review=None):
    """Read original native artifacts for both candidates before handing them to G5 metrics."""
    stage = plan["stage"]
    metrics.require(stage in ("calibration", "locked") and index["stage"] == stage and
                    metrics.digest(plan) == index["design_sha256"] and index["packs"] == plan["packs"],
                    "replay archive and study design differ")
    phrases, sessions = metrics.cells(plan, stage)
    metrics.require(set(index["trials"]) == set(metrics.TARGETS) and set(audio) == set(phrases),
                    "incomplete dual-candidate or original phrase roster")
    receipts = dict(stage=stage, design_sha256=metrics.digest(plan), packs=plan["packs"], audio=audio, replays={})
    metrics.validate_trace(plan, receipts, stage)
    for candidate in metrics.TARGETS:
        if stage == "calibration":
            points = plan["grid"]
        else:
            lock = index["calibration_lock"]
            metrics.require(lock["ready"] and metrics.digest(lock) == plan["calibration_lock_sha256"],
                            "cannot unlock a changed calibration")
            w = lock["working_points"][candidate]
            metrics.require(w["pack_sha256"] == plan["packs"][candidate] and
                            w["candidate_id"] == binding.CANDIDATES[candidate][0], "wrong model's operating point")
            points = [{k: w[k] for k in ("max_gap_samples", "cooldown_samples")}]
        runs = [dict(parameters=p, phrases={}, sessions={}) for p in points]
        trials = index["trials"][candidate]
        metrics.require(set(trials) == set(phrases) | set(sessions), "missing registered replay entry")
        for ident, loc in trials.items():
            is_phrase = ident in phrases
            if is_phrase and audio[ident]["generation"] == "failed":
                metrics.require(loc is None, "generation failure has a native replay")
                for rec in runs:
                    rec["phrases"][ident] = None
                continue
            samples = audio[ident]["samples"] if is_phrase else sessions[ident]["samples"]
            pcm_hash = audio[ident]["pcm_sha256"] if is_phrase else sessions[ident]["mother_sha256"]
            folder = (root / loc["directory"]).resolve()
            metrics.require(folder.is_relative_to(root.resolve()) and folder.is_dir(), "invalid native evidence folder")
            doc = metrics.read_pinned(folder / "returned.json", loc["returned_sha256"])
            started = json.loads((folder / "started.json").read_bytes())
            request = metrics.read_pinned(folder / "request.json", loc["request_sha256"])
            verify_trial(request, plan, candidate)
            metrics.require(request["trial_id"] == ident and request["pcm_sha256"] == pcm_hash and
                            request["samples"] == samples and request["runner_sha256"] == index["runner_sha256"]
                            and request["parameters"] == points, "original trial request changed")
            record = (folder / "working-point.binding").read_bytes()
            expected_record = binding.RECORD.pack(b"KWV7BND1", binding.CANDIDATES[candidate][1],
                                *metrics.point_parameters(points[0]), binding.hex_digest(plan["packs"][candidate]),
                                binding.hex_digest(request["frontend_sha256"]), binding.hex_digest(request["firmware_sha256"]))
            metrics.require(record == expected_record and hashlib.sha256(record).hexdigest() == doc["binding_sha256"],
                            "native candidate binding differs from requested operating point")
            metrics.require(all(doc[k] == started[k] for k in ("candidate", "pack_sha256", "pcm_sha256",
                            "runner_sha256", "input_sha256", "binding_sha256", "frontend_sha256", "firmware_sha256")) and doc["input_sha256"] == loc["request_sha256"] and
                            doc["candidate"] == candidate and doc["pack_sha256"] == plan["packs"][candidate] and
                            doc["runner_sha256"] == index["runner_sha256"] and doc["trial_id"] == ident and
                            doc["stage"] == stage and doc["design_sha256"] == receipts["design_sha256"] and
                            doc["samples"] == samples and doc["pcm_sha256"] == pcm_hash and doc["native_forwards"] == 1,
                            "native start/return, model, sample clock or source changed")
            logits = folder / "native-logits.f32"
            callbacks = folder / "native-events.tsv"
            metrics.require(file_sha(logits) == doc["native_logits_sha256"] and
                            file_sha(callbacks) == doc["native_events_sha256"], "native artifact hash mismatch")
            events = inspect_frames(logits, points, samples)
            native = [tuple(map(int, line.split("\t"))) for line in callbacks.read_text("ascii").splitlines()]
            metrics.require(native == [(binding.CANDIDATES[candidate][1], f, s) for f, s in events[0]]
                            and doc["frames"] == logits.stat().st_size // LOGITS.size,
                            "callback, frame total or keyword identity mismatch")
            for j, (point, seq) in enumerate(zip(points, events)):
                clocks = [clock for _,clock in seq]
                metrics.require(doc["points"][j] == dict(parameters=point, event_samples=clocks),
                                "stored events diverged from native emissions")
                if is_phrase:
                    runs[j]["phrases"][ident] = clocks
                else:
                    runs[j]["sessions"][ident] = len(clocks)
            metrics.require(len(doc["points"]) == len(points), "unregistered decoder points")
        receipts["replays"][candidate] = runs
    if stage == "locked":
        metrics.require(isinstance(rate_review, dict) and set(rate_review) == set(metrics.TARGETS),
                        "locked session-rate review is required")
        receipts["rate_assessment"] = rate_review
    return receipts


def assemble_cli(argv):
    p = argparse.ArgumentParser(description="Recompute dual-candidate G5 replay receipts from native files.")
    for name in ("design", "audio-outcomes", "index"):
        p.add_argument("--" + name, required=True, type=Path)
        p.add_argument("--" + name + "-sha256", required=True)
    p.add_argument("--rate-review", type=Path)
    p.add_argument("--rate-review-sha256")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args(argv)
    plan = metrics.read_pinned(a.design, a.design_sha256)
    audio = metrics.read_pinned(a.audio_outcomes, a.audio_outcomes_sha256)
    index = metrics.read_pinned(a.index, a.index_sha256)
    rates = metrics.read_pinned(a.rate_review, a.rate_review_sha256) if a.rate_review else None
    result = assemble(plan, audio, index, a.root, rates)
    with a.output.open("x") as stream:
        json.dump(result, stream, separators=(",", ":"), sort_keys=True, allow_nan=False)
        stream.write("\n")


def main():
    if sys.argv[1:2] == ["assemble"]:
        return assemble_cli(sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("request", "design", "pack", "model-manifest", "runner", "audio", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--request-sha256", required=True)
    p.add_argument("--design-sha256", required=True)
    p.add_argument("--candidate", required=True, choices=tuple(binding.CANDIDATES))
    a = p.parse_args()
    request = metrics.read_pinned(a.request, a.request_sha256)
    plan = metrics.read_pinned(a.design, a.design_sha256)
    run(request, a.request_sha256, plan, a.candidate, a.pack, a.model_manifest, a.runner, a.audio, a.output, a.request.read_bytes())


if __name__ == "__main__":
    main()
