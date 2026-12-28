#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import queue
import random
import struct
import subprocess
import sys
import threading
import wave

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "tools")]
from frontend_spec import SAMPLE_RATE_HZ  # noqa: E402
from corpus_identity import rebind_audio_path  # noqa: E402
from synthetic_audio import clamp16, noise_profile  # noqa: E402


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_wav(path: pathlib.Path, samples: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(SAMPLE_RATE_HZ)
        writer.writeframes(b"".join(struct.pack("<h", value) for value in samples))


def read_wav(path: pathlib.Path) -> list[int]:
    with wave.open(str(path), "rb") as reader:
        if (
            reader.getnchannels() != 1
            or reader.getframerate() != SAMPLE_RATE_HZ
            or reader.getsampwidth() != 2
            or reader.getcomptype() != "NONE"
        ):
            raise ValueError(f"hard-negative WAV must be mono 16-kHz PCM16: {path}")
        raw = reader.readframes(reader.getnframes())
    if not raw:
        raise ValueError(f"hard-negative WAV is empty: {path}")
    return list(struct.unpack("<" + "h" * (len(raw) // 2), raw))


def load_negative_manifest(path: pathlib.Path) -> list[dict]:
    manifest = path.resolve()
    if not manifest.is_file():
        raise ValueError(f"hard-negative manifest does not exist: {manifest}")
    clips: list[dict] = []
    for line_no, raw in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        cols = raw.split("\t")
        source = pathlib.Path(cols[0])
        if not source.is_absolute():
            source = (manifest.parent / source).resolve()
        else:
            source = source.resolve()
        if not source.is_file():
            raise ValueError(f"{manifest}:{line_no}: hard-negative WAV is missing: {source}")
        samples = read_wav(source)
        clips.append(
            {
                "path": str(source),
                "sha256": sha256_file(source),
                "samples": samples,
                "seconds": len(samples) / SAMPLE_RATE_HZ,
            }
        )
    if not clips:
        raise ValueError("hard-negative manifest contains no WAV clips")
    return clips


def reader_thread(stream, output: queue.Queue) -> None:
    try:
        for raw in stream:
            if raw.strip():
                output.put(("detection", raw.strip()))
    except BaseException as exc:  # pragma: no cover - defensive thread boundary
        output.put(("error", repr(exc)))
    finally:
        output.put(("eof", ""))


def generate_second(rng: random.Random, index: int) -> tuple[list[int], dict]:
    profiles = ("white", "fan", "motor", "media")
    profile = profiles[(index // 17 + rng.randrange(len(profiles))) % len(profiles)]
    noise = noise_profile(profile, SAMPLE_RATE_HZ, rng)
    amplitude = rng.uniform(600.0, 8500.0)
    # Slowly moving gain plus optional second colored layer models TV/motor mixtures.
    wobble_hz = rng.uniform(0.07, 0.45)
    result = [
        clamp16(value * amplitude * (0.78 + 0.22 * math.sin(2.0 * math.pi * wobble_hz * n / SAMPLE_RATE_HZ)))
        for n, value in enumerate(noise)
    ]
    mixed = rng.random() < 0.35
    if mixed:
        other = noise_profile("media" if profile != "media" else "motor", SAMPLE_RATE_HZ, rng)
        layer = rng.uniform(350.0, 2600.0)
        result = [clamp16(value + layer * extra) for value, extra in zip(result, other)]
    return result, {"profile": profile, "amplitude": amplitude, "mixed": mixed}


def drain_events(
    events: queue.Queue,
    detections: list[dict],
    consumption: list[dict],
) -> None:
    while True:
        try:
            kind, payload = events.get_nowait()
        except queue.Empty:
            return
        if kind == "error":
            raise RuntimeError(f"stream reader failed: {payload}")
        if kind != "detection":
            continue
        row = json.loads(payload)
        if not isinstance(row, dict):
            raise ValueError("raw stream runner emitted non-object JSON")
        if row.get("type") == "stats":
            consumption.append(row)
            continue
        detections.append(row)


def materialize_captures(
    *,
    detections: list[dict],
    spool_path: pathlib.Path,
    output: pathlib.Path,
    context_samples: int,
    total_samples: int,
) -> list[dict]:
    expected_bytes = total_samples * 2
    if spool_path.stat().st_size != expected_bytes:
        raise ValueError(
            "stream capture spool byte count mismatch: "
            f"{spool_path.stat().st_size} != {expected_bytes}"
        )
    captures: list[dict] = []
    with spool_path.open("rb") as stream:
        for index, row in enumerate(detections):
            time_s = float(row.get("time_s", math.nan))
            if not math.isfinite(time_s) or time_s < 0.0:
                raise ValueError(f"detection[{index}].time_s must be finite and >= 0")
            center = int(round(time_s * SAMPLE_RATE_HZ))
            if center > total_samples:
                raise ValueError(
                    f"detection[{index}] occurs beyond generated stream: "
                    f"{center} > {total_samples}"
                )
            requested_start = center - context_samples
            requested_end = center + context_samples
            start = max(0, requested_start)
            end = min(total_samples, requested_end)
            if end < start:
                raise ValueError(f"detection[{index}] capture interval is invalid")
            byte_count = (end - start) * 2
            stream.seek(start * 2)
            pcm = stream.read(byte_count)
            if len(pcm) != byte_count:
                raise ValueError(
                    f"detection[{index}] capture spool is truncated: "
                    f"{len(pcm)} != {byte_count}"
                )
            path = (
                output
                / "captures"
                / f"fa-{index:04d}-kw{int(row['keyword_id'])}.wav"
            )
            capture = rebind_audio_path(row, str(path))
            path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(path), "wb") as writer:
                writer.setnchannels(1)
                writer.setsampwidth(2)
                writer.setframerate(SAMPLE_RATE_HZ)
                writer.writeframes(pcm)
            captures.append(
                {
                    **capture,
                    "sha256": sha256_file(path),
                    "start_sample": start,
                    "end_sample": end,
                    "requested_start_sample": requested_start,
                    "requested_end_sample": requested_end,
                    "context_truncated_before": start != requested_start,
                    "context_truncated_after": end != requested_end,
                }
            )
    return captures


def verify_supply_consumption(
    generated: int,
    consumption: list[dict],
    *,
    allow_unverified: bool = False,
) -> tuple[int | None, int | None]:
    """Reconcile scheduler supply against engine-side consumption.

    Returns (processed_samples, consumption_mismatch_samples). Raises
    RuntimeError on a proof failure unless allow_unverified is set. Kept as a
    pure function so the gate is unit-testable without a compiled runner.
    """
    if len(consumption) > 1:
        raise RuntimeError(f"runner emitted {len(consumption)} stats records; expected at most one")
    if consumption:
        raw_processed = consumption[0].get("processed_samples")
        if isinstance(raw_processed, bool) or not isinstance(raw_processed, int) or raw_processed < 0:
            raise RuntimeError("runner stats.processed_samples must be a non-negative integer")
        processed_samples = raw_processed
        if processed_samples != generated:
            mismatch = generated - processed_samples
            if not allow_unverified:
                raise RuntimeError(
                    "supply/consumption mismatch: harness wrote "
                    f"{generated} samples but engine accepted {processed_samples} "
                    f"(delta {mismatch}); the stream was truncated"
                )
            return processed_samples, mismatch
        return processed_samples, None
    if not allow_unverified:
        raise RuntimeError(
            "runner emitted no consumption stats; use --allow-unverified-consumption "
            "only for legacy runners whose exposure cannot be verified"
        )
    return None, None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=pathlib.Path)
    parser.add_argument("--model", required=True, type=pathlib.Path)
    parser.add_argument("--keywords", required=True, type=pathlib.Path)
    parser.add_argument("--seconds", required=True, type=int)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--output-dir", required=True, type=pathlib.Path)
    parser.add_argument("--max-far-per-hour", type=float, default=0.0)
    parser.add_argument("--capture-context-seconds", type=float, default=2.0)
    parser.add_argument("--negative-manifest", type=pathlib.Path)
    parser.add_argument("--hard-negative-rate-per-minute", type=float, default=0.0)
    parser.add_argument("--min-hard-negative-injections-per-clip", type=int)
    parser.add_argument("--coverage-hard-negative-gain", type=float, default=0.90)
    parser.add_argument(
        "--allow-unverified-consumption",
        action="store_true",
        help="allow runners that do not report processed_samples (legacy fallback)",
    )
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be > 0")
    if args.max_far_per_hour < 0.0 or not math.isfinite(args.max_far_per_hour):
        parser.error("--max-far-per-hour must be finite and >= 0")
    if (not math.isfinite(args.capture_context_seconds)
            or args.capture_context_seconds < 0.0 or args.capture_context_seconds > 10.0):
        parser.error("--capture-context-seconds must be in [0,10]")
    if (
        args.hard_negative_rate_per_minute < 0.0
        or args.hard_negative_rate_per_minute > 60.0
        or not math.isfinite(args.hard_negative_rate_per_minute)
    ):
        parser.error("--hard-negative-rate-per-minute must be finite and in [0,60]")
    if not math.isfinite(args.coverage_hard_negative_gain) or not (
        0.0 < args.coverage_hard_negative_gain <= 1.0
    ):
        parser.error("--coverage-hard-negative-gain must be finite and in (0,1]")
    if args.min_hard_negative_injections_per_clip is not None and (
        args.min_hard_negative_injections_per_clip < 0
    ):
        parser.error("--min-hard-negative-injections-per-clip must be >= 0")
    if args.hard_negative_rate_per_minute > 0.0 and args.negative_manifest is None:
        parser.error("--negative-manifest is required when hard-negative injection is enabled")

    min_injections_per_clip = args.min_hard_negative_injections_per_clip
    if min_injections_per_clip is None:
        min_injections_per_clip = 1 if args.negative_manifest is not None else 0
    if min_injections_per_clip > 0 and args.negative_manifest is None:
        parser.error(
            "--negative-manifest is required when per-clip hard-negative coverage is enabled"
        )

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    negative_manifest = args.negative_manifest.resolve() if args.negative_manifest else None
    negative_clips = load_negative_manifest(negative_manifest) if negative_manifest else []

    coverage_schedule: list[int] = []
    coverage_targets: list[int] = []
    max_clip_span_seconds = 0
    if negative_clips and min_injections_per_clip > 0:
        coverage_rng = random.Random(args.seed ^ 0x5F3759DF)
        for _ in range(min_injections_per_clip):
            order = list(range(len(negative_clips)))
            coverage_rng.shuffle(order)
            coverage_schedule.extend(order)
        max_clip_span_seconds = max(
            1, max(int(math.ceil(float(clip["seconds"]))) for clip in negative_clips)
        )
        latest_start = args.seconds - max_clip_span_seconds
        if latest_start < 0:
            parser.error("stream duration is shorter than the longest hard-negative clip")
        if len(coverage_schedule) == 1:
            coverage_targets = [0]
        else:
            stride = latest_start / float(len(coverage_schedule) - 1)
            if stride < float(max_clip_span_seconds):
                parser.error(
                    "stream duration is too short to guarantee requested per-clip hard-negative coverage"
                )
            coverage_targets = [
                int(round(index * stride)) for index in range(len(coverage_schedule))
            ]

    process = subprocess.Popen(
        [
            str(args.runner.resolve()),
            str(args.model.resolve()),
            str(args.keywords.resolve()),
            f"far-stream-seed-{args.seed}",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=False,
        bufsize=0,
    )
    assert process.stdin is not None
    assert process.stdout is not None
    events: queue.Queue = queue.Queue()
    text_stdout = (line.decode("utf-8") for line in iter(process.stdout.readline, b""))
    thread = threading.Thread(target=reader_thread, args=(text_stdout, events), daemon=True)
    thread.start()

    context = int(round(args.capture_context_seconds * SAMPLE_RATE_HZ))
    generated = 0
    detections: list[dict] = []
    consumption: list[dict] = []
    captures: list[dict] = []
    profile_seconds: dict[str, int] = {}
    injections: list[dict] = []
    injection_counts = {str(clip["sha256"]): 0 for clip in negative_clips}
    coverage_cursor = 0
    coverage_forced_injections = 0
    active_clip: dict | None = None
    active_offset = 0
    active_gain = 1.0
    injected_samples = 0
    injection_probability = args.hard_negative_rate_per_minute / 60.0
    spool_path = output.parent / f".{output.name}-capture-spool.pcm16le"
    if spool_path.exists():
        spool_path.unlink()
    spool = spool_path.open("wb")

    try:
        for second in range(args.seconds):
            samples, scene = generate_second(rng, second)
            profile_seconds[scene["profile"]] = profile_seconds.get(scene["profile"], 0) + 1
            if active_clip is None and negative_clips:
                start_clip: dict | None = None
                start_gain = 1.0
                coverage_required = False
                if (
                    coverage_cursor < len(coverage_schedule)
                    and second >= coverage_targets[coverage_cursor]
                ):
                    start_clip = negative_clips[coverage_schedule[coverage_cursor]]
                    start_gain = args.coverage_hard_negative_gain
                    coverage_required = True
                    coverage_cursor += 1
                    coverage_forced_injections += 1
                else:
                    next_target = (
                        coverage_targets[coverage_cursor]
                        if coverage_cursor < len(coverage_targets)
                        else None
                    )
                    random_start_is_safe = (
                        next_target is None
                        or next_target - second > max_clip_span_seconds
                    )
                    if random_start_is_safe and rng.random() < injection_probability:
                        start_clip = rng.choice(negative_clips)
                        start_gain = rng.uniform(0.65, 1.0)
                if start_clip is not None:
                    active_clip = start_clip
                    active_offset = 0
                    active_gain = start_gain
                    injection_counts[str(active_clip["sha256"])] += 1
                    injections.append(
                        {
                            "start_second": second,
                            "source_path": active_clip["path"],
                            "source_sha256": active_clip["sha256"],
                            "source_seconds": active_clip["seconds"],
                            "gain": active_gain,
                            "coverage_required": coverage_required,
                        }
                    )
            if active_clip is not None:
                source_samples = active_clip["samples"]
                mix_count = min(len(samples), len(source_samples) - active_offset)
                samples = [
                    clamp16(value + source_samples[active_offset + index] * active_gain)
                    if index < mix_count
                    else value
                    for index, value in enumerate(samples)
                ]
                injected_samples += mix_count
                active_offset += mix_count
                if active_offset >= len(source_samples):
                    active_clip = None
                    active_offset = 0
                    active_gain = 1.0

            raw_samples = struct.pack("<" + "h" * len(samples), *samples)
            process.stdin.write(raw_samples)
            process.stdin.flush()
            spool.write(raw_samples)
            generated += len(samples)
            drain_events(events, detections, consumption)
    finally:
        spool.close()
        process.stdin.close()
    return_code = process.wait(timeout=30)
    thread.join(timeout=5)
    drain_events(events, detections, consumption)
    if return_code != 0:
        try:
            spool_path.unlink()
        except FileNotFoundError:
            pass
        stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        raise RuntimeError(f"raw stream runner failed ({return_code}): {stderr}")

    # Supply/consumption proof: the samples the harness wrote must equal the
    # samples the engine reports accepting. A runner that silently truncates
    # its input (text-mode 0x1A, a read-error swallowed as EOF, a broken pipe)
    # otherwise inflates the apparent exposure. This closes that gap with an
    # engine-side measurement instead of trusting the scheduler's counter.
    processed_samples, consumption_mismatch = verify_supply_consumption(
        generated, consumption, allow_unverified=args.allow_unverified_consumption
    )

    try:
        captures = materialize_captures(
            detections=detections,
            spool_path=spool_path,
            output=output,
            context_samples=context,
            total_samples=generated,
        )
    finally:
        try:
            spool_path.unlink()
        except FileNotFoundError:
            pass

    audio_hours = args.seconds / 3600.0
    far = len(detections) / audio_hours
    detections_path = output / "detections.jsonl"
    detections_path.write_text(
        "\n".join(json.dumps(row, sort_keys=True, allow_nan=False) for row in detections)
        + ("\n" if detections else ""),
        encoding="utf-8",
    )
    captures_path = output / "captures.jsonl"
    captures_path.write_text(
        "\n".join(json.dumps(row, sort_keys=True, allow_nan=False) for row in captures)
        + ("\n" if captures else ""),
        encoding="utf-8",
    )
    injections_path = output / "hard-negative-injections.jsonl"
    injections_path.write_text(
        "\n".join(json.dumps(row, sort_keys=True, allow_nan=False) for row in injections)
        + ("\n" if injections else ""),
        encoding="utf-8",
    )

    observed_counts = list(injection_counts.values())
    unique_clips_injected = sum(1 for count in observed_counts if count > 0)
    min_observed_injections_per_clip = min(observed_counts) if observed_counts else 0
    full_negative_manifest_coverage = (
        not negative_clips
        or min_observed_injections_per_clip >= min_injections_per_clip
    )
    consumption_verified = processed_samples is not None and processed_samples == generated
    qualified = (
        far <= args.max_far_per_hour
        and full_negative_manifest_coverage
        and consumption_verified
    )
    summary = {
        "schema_version": 2,
        "evidence_class": "synthetic-streaming-far",
        "seconds": args.seconds,
        "audio_hours": audio_hours,
        "seed": args.seed,
        "false_accepts": len(detections),
        "far_per_hour": far,
        "max_far_per_hour": args.max_far_per_hour,
        "supplied_samples": generated,
        "runner_processed_samples": processed_samples,
        "consumption_mismatch_samples": consumption_mismatch,
        "consumption_verified": consumption_verified,
        "qualified": qualified,
        "profile_seconds": profile_seconds,
        "hard_negative_rate_per_minute": args.hard_negative_rate_per_minute,
        "hard_negative_injections": len(injections),
        "hard_negative_audio_seconds": injected_samples / SAMPLE_RATE_HZ,
        "negative_manifest_sha256": sha256_file(negative_manifest) if negative_manifest else None,
        "negative_manifest_clips": len(negative_clips),
        "unique_hard_negative_clips_injected": unique_clips_injected,
        "min_hard_negative_injections_per_clip": min_injections_per_clip,
        "min_observed_hard_negative_injections_per_clip": min_observed_injections_per_clip,
        "full_negative_manifest_coverage": full_negative_manifest_coverage,
        "coverage_forced_injections": coverage_forced_injections,
        "coverage_hard_negative_gain": (
            args.coverage_hard_negative_gain if negative_clips and min_injections_per_clip > 0 else None
        ),
        "runner_sha256": sha256_file(args.runner),
        "model_sha256": sha256_file(args.model),
        "keyword_pack_sha256": sha256_file(args.keywords),
        "detections_sha256": sha256_file(detections_path),
        "captures_sha256": sha256_file(captures_path),
        "hard_negative_injections_sha256": sha256_file(injections_path),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0 if summary["qualified"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (json.JSONDecodeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
