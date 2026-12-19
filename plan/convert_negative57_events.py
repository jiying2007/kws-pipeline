#!/usr/bin/env python3
"""Convert independent HI-MIA holdout per-event scores into harness JSONL.

The source ``kws-negative57-events-v1`` export stores the RAW output of
``candidates()``: every frame where a word stays above the argmax is emitted,
so one acoustic event produces several adjacent frames (e.g. frames
22514-22517).  The authoritative gate57 replay de-duplicates with a 30-frame
cooldown before counting false alarms.  Counting raw candidates overstates
false alarms and therefore FAR.

This converter reproduces the gate57 ``replay()`` cooldown, keeps one
detection per cooldown window, and maps feature-frame indices to seconds:

    frame -> time_s = frame * FRAME_SECONDS   (FRAME_SECONDS = 0.02)

Derivation: ``run()`` emits one z frame per two 10 ms AFE feature frames, so
one z frame is 20 ms; ``replay()`` maps ``block = frame // 2`` at
BLOCK_SECONDS=0.04, consistent with 20 ms per frame.

Usage (offline, no model replay required):

    python3 plan/convert_negative57_events.py \
        --events <negative57-events.json> \
        --model old \
        --out-dir <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

SCHEMA = "kws-negative57-converter-v1"
SOURCE_SCHEMA = "kws-negative57-events-v1"
FRAME_SECONDS = 0.02
COOLDOWN_FRAMES = 30
DEFAULT_THRESHOLDS = (0.50, 0.70)  # gate57 replay (50, 70) / 100, per word 1/2


def load_events(path: pathlib.Path) -> dict:
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != SOURCE_SCHEMA:
        raise ValueError(f"{path}: expected schema {SOURCE_SCHEMA}")
    streams = data.get("streams")
    if not isinstance(streams, list) or not streams:
        raise ValueError(f"{path}: streams must be a non-empty list")
    return data


def replay_events(pairs: list, thresholds: tuple[float, float],
                  cooldown: int = COOLDOWN_FRAMES,
                  frame_seconds: float = FRAME_SECONDS) -> list[dict]:
    """Reproduce gate57 replay cooldown while retaining confidence/time.

    ``pairs`` are raw candidates ``[frame, word, confidence]`` sorted by frame.
    A frame over its word threshold starts a cooldown; later frames within
    ``cooldown`` frames are suppressed. One detection per accepted frame.
    """
    if not (0.0 < frame_seconds and cooldown >= 1):
        raise ValueError("frame_seconds must be positive and cooldown >= 1")
    if len(thresholds) != 2 or any(not 0.0 <= t <= 1.0 for t in thresholds):
        raise ValueError("thresholds must be two probabilities in [0,1]")
    ready = 0
    detections: list[dict] = []
    for index, item in enumerate(sorted(pairs, key=lambda row: int(row[0]))):
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            raise ValueError(f"candidate {index} must be [frame, word, confidence]")
        frame, word, confidence = int(item[0]), int(item[1]), float(item[2])
        if word not in (1, 2):
            raise ValueError(f"candidate {index}: word must be 1 or 2")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"candidate {index}: confidence must be in [0,1]")
        if frame < ready or confidence < thresholds[word - 1]:
            continue
        detections.append({
            "frame": frame,
            "keyword_id": word,
            "time_s": round(frame * frame_seconds, 6),
            "confidence": confidence,
        })
        ready = frame + cooldown
    return detections


def convert(data: dict, model: str, *, thresholds: tuple[float, float],
            cooldown: int = COOLDOWN_FRAMES,
            frame_seconds: float = FRAME_SECONDS,
            prefix: str = "neg57") -> tuple[list[dict], list[dict], dict]:
    if model not in data.get("models", {}):
        raise ValueError(f"unknown model {model!r}; available: {sorted(data['models'])}")
    references: list[dict] = []
    detections: list[dict] = []
    raw_count = 0
    per_stream: dict[str, int] = {}
    for stream in data["streams"]:
        speaker = str(stream["speaker"])
        samples = int(stream["samples"])
        if samples <= 0:
            raise ValueError(f"speaker {speaker}: samples must be positive")
        duration = samples / 16000.0
        name = f"{prefix}-{speaker}"
        references.append({
            "recording": name,
            "duration_s": round(duration, 6),
            "expected": [],  # independent holdout streams are negatives only
            "speaker_id": speaker,
            "clips": int(stream["clips"]),
        })
        pairs = stream["events"].get(model, [])
        raw_count += len(pairs)
        kept = replay_events(pairs, thresholds, cooldown=cooldown,
                             frame_seconds=frame_seconds)
        per_stream[speaker] = len(kept)
        for detection in kept:
            if detection["time_s"] > duration:
                raise ValueError(f"speaker {speaker}: detection time exceeds duration")
            detections.append({
                "recording": name,
                "keyword_id": detection["keyword_id"],
                "time_s": detection["time_s"],
                "confidence": detection["confidence"],
            })
    exposure_hours = sum(s["samples"] for s in data["streams"]) / 16000.0 / 3600.0
    meta = {
        "schema": SCHEMA,
        "source_schema": SOURCE_SCHEMA,
        "model": model,
        "model_sha256": data["models"][model],
        "thresholds": list(thresholds),
        "cooldown_frames": cooldown,
        "frame_seconds": frame_seconds,
        "streams": len(references),
        "clips": sum(int(s["clips"]) for s in data["streams"]),
        "exposure_hours": round(exposure_hours, 6),
        "raw_candidates": raw_count,
        "deduplicated_detections": len(detections),
        "per_stream_detections": per_stream,
        "confidence_source": "raw-candidate-min-of-adjacent-frames",
        "cooldown_semantics": "gate57-replay-v1",
    }
    return references, detections, meta


def write_outputs(out_dir: pathlib.Path, references: list[dict],
                  detections: list[dict], meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("references.jsonl", references),
                       ("detections.jsonl", detections)):
        (out_dir / name).write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                    for row in rows),
            encoding="utf-8",
        )
    (out_dir / "adapter-meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=pathlib.Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--threshold", type=float, action="append", default=None,
                        help="per-word threshold (repeat 2x; default 0.50 0.70)")
    parser.add_argument("--cooldown-frames", type=int, default=COOLDOWN_FRAMES)
    parser.add_argument("--frame-seconds", type=float, default=FRAME_SECONDS)
    parser.add_argument("--prefix", default="neg57")
    args = parser.parse_args(argv)

    thresholds = (tuple(args.threshold) if args.threshold
                  else DEFAULT_THRESHOLDS)
    if len(thresholds) != 2:
        parser.error("provide exactly two --threshold values (word1, word2)")
    data = load_events(args.events)
    refs, dets, meta = convert(
        data, args.model, thresholds=thresholds, cooldown=args.cooldown_frames,
        frame_seconds=args.frame_seconds, prefix=args.prefix,
    )
    meta["events_sha256"] = hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    write_outputs(args.out_dir, refs, dets, meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
