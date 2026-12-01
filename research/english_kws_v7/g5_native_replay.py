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


def run(request, request_sha, plan, candidate, pack, manifest, runner, source, output):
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
                   pcm_sha256=request["pcm_sha256"], runner_sha256=request["runner_sha256"])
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("request", "design", "pack", "model-manifest", "runner", "audio", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--request-sha256", required=True)
    p.add_argument("--design-sha256", required=True)
    p.add_argument("--candidate", required=True, choices=tuple(binding.CANDIDATES))
    a = p.parse_args()
    request = metrics.read_pinned(a.request, a.request_sha256)
    plan = metrics.read_pinned(a.design, a.design_sha256)
    run(request, a.request_sha256, plan, a.candidate, a.pack, a.model_manifest, a.runner, a.audio, a.output)


if __name__ == "__main__":
    main()
