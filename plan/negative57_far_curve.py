#!/usr/bin/env python3
"""FAR-vs-threshold curve on the independent HI-MIA holdout negative streams.

Uses the authoritative FAR upper bound and required-exposure helpers from
``eval/score_events.py`` (single statistical implementation). Input is the
raw per-event export ``kws-negative57-events-v1``; replay cooldown is applied
per threshold via ``plan/convert_negative57_events.py`` so adjacent frames of
one acoustic event are counted once.

Exposure is fixed at the 15 holdout streams (2.8071 h). At FAR=0.10/h with
95% confidence, 0 false alarms still needs 29.96 h, so every point is
exposure-limited; the report says so explicitly instead of picking a point.

Usage:

    python3 plan/negative57_far_curve.py \
        --events <negative57-events.json> \
        --out <curve.json> \
        --target-far 0.10
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "plan"))

import score_events as se  # noqa: E402
import convert_negative57_events as conv  # noqa: E402

SCHEMA = "kws-negative57-far-curve-v1"
Z95_ONE_SIDED = 1.6448536269514722
# Named checkpoints: default gate57 operating point (0.70) plus round values
# so the report can be read without locating an exact observed score.
CHECKPOINTS = (1.0, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45)


def build_curve(data: dict, *, target_far: float, confidence: float,
                thresholds: list[tuple[float, float]] | None = None) -> dict:
    streams = data["streams"]
    total_samples = sum(int(s["samples"]) for s in streams)
    hours = se.stream_hours(total_samples)
    all_scores = sorted(
        {float(e[2]) for s in streams for ev in s["events"].values() for e in ev},
        reverse=True,
    )
    if thresholds is None:
        # sweep observed scores plus named checkpoints (default gate 0.70)
        grid = sorted({round(t, 4) for t in all_scores} | set(CHECKPOINTS),
                      reverse=True)
        thresholds = [(t, t) for t in grid]

    models = {}
    for model in sorted(data["models"]):
        # A point whose threshold exceeds every observed confidence is degenerate:
        # it yields 0 false accepts only because nothing can ever cross it, not
        # because the model is safe at a usable operating point. Such a point must
        # not be counted as a viable FAR solution.
        model_scores = [float(e[2]) for s in streams
                        for e in s["events"].get(model, [])]
        max_score = max(model_scores) if model_scores else None
        points = []
        for w1, w2 in thresholds:
            detections = []
            for stream in streams:
                kept = conv.replay_events(
                    stream["events"].get(model, []), (w1, w2))
                for item in kept:
                    detections.append((item["keyword_id"], item["confidence"]))
            false_accepts = len(detections)
            far = (false_accepts / hours) if hours > 0 else None
            upper = se.poisson_rate_upper_bound_per_hour(
                false_accepts, hours, confidence=confidence)
            required = se.required_negative_hours(
                false_accepts, target_far, confidence=confidence)
            points.append({
                "threshold_word1": w1,
                "threshold_word2": w2,
                "false_accepts": false_accepts,
                "false_accepts_word1": sum(1 for w, _ in detections if w == 1),
                "false_accepts_word2": sum(1 for w, _ in detections if w == 2),
                "negative_hours": round(hours, 6),
                "negative_far_per_hour": far,
                "negative_far_upper95_per_hour": upper,
                "required_negative_hours": required,
                "exposure_ok": bool(hours >= required),
                "degenerate": bool(max_score is not None and w2 > max_score),
            })
        far_feasible = [p for p in points
                        if p["negative_far_per_hour"] is not None
                        and p["negative_far_per_hour"] <= target_far]
        degenerate_feasible = [p for p in far_feasible if p["degenerate"]]
        # Degenerate 0-FA points still count as exposure-limited (the honest
        # statement is "even this point lacks exposure"), but they can never be
        # a viable/OK operating point.
        exposure_limited = [p for p in far_feasible if not p["exposure_ok"]]
        viable = [p for p in far_feasible
                  if p["exposure_ok"] and not p["degenerate"]]
        if viable:
            status = "OK"
        elif exposure_limited:
            status = "INSUFFICIENT_EXPOSURE"
        else:
            status = "NO_OPERATING_POINT"
        models[model] = {
            "model_sha256": data["models"][model],
            "raw_candidates": sum(len(s["events"].get(model, [])) for s in streams),
            "points": points,
            "status": status,
            "far_feasible_points": len(far_feasible),
            "degenerate_feasible_points": len(degenerate_feasible),
            "exposure_limited_points": len(exposure_limited),
        }

    report = {
        "schema": SCHEMA,
        "source_events_sha256": hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "streams": len(streams),
        "clips": sum(int(s["clips"]) for s in streams),
        "samples": total_samples,
        "exposure_hours": round(hours, 6),
        "target_far_per_hour": target_far,
        "confidence": confidence,
        "cooldown_frames": conv.COOLDOWN_FRAMES,
        "frame_seconds": conv.FRAME_SECONDS,
        "single_implementation": "eval/score_events.py",
        "models": models,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--target-far", type=float, default=0.10)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--checkpoints-only", action="store_true",
                        help="scan only the named operating-point checkpoints instead of "
                             "every observed score; much faster on large corpora and "
                             "sufficient for the default-gate decision")
    args = parser.parse_args(argv)

    data = conv.load_events(args.events)
    thresholds = None
    if args.checkpoints_only:
        thresholds = [(t, t) for t in CHECKPOINTS]
    report = build_curve(data, target_far=args.target_far,
                         confidence=args.confidence, thresholds=thresholds)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((text + "\n").encode("utf-8"))
    summary = {
        "status_by_model": {m: v["status"] for m, v in report["models"].items()},
        "exposure_hours": report["exposure_hours"],
        "target_far_per_hour": report["target_far_per_hour"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
