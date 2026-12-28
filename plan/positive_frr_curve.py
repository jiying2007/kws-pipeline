#!/usr/bin/env python3
"""Derive a per-model positive FRR curve from kws-positive-events-v1.

Uses the same replay cooldown (30 frames) and frame->seconds axis as the
negative FAR curve, so the output can be fed directly to
joint_operating_point.py as its ``positive-curve``. FRR is worst-keyword:
a positive slot counts as a hit only if replay produced an event with the
expected keyword id inside the slot's [0, duration_s] window.

Run:
    python3 plan/positive_frr_curve.py \\
        --events <positive-events.json> \\
        --out <positive-curve.json>
"""
from __future__ import annotations

import argparse
import json
import pathlib

import convert_negative57_events as conv

DEFAULT_GRID = (
    0.70, 0.80, 0.85, 0.90, 0.92, 0.94, 0.945, 0.95,
    0.955, 0.96, 0.965, 0.97, 0.98, 1.0,
)


def frr_curve(events: dict, grid: tuple[float, ...] = DEFAULT_GRID) -> dict:
    """Return a curve dict with points [{threshold, worst_keyword_frr}]."""
    if events.get("schema") != "kws-positive-events-v1":
        raise ValueError("schema must be kws-positive-events-v1")
    frame_seconds = float(events.get("frame_seconds", conv.FRAME_SECONDS))
    models = sorted(events.get("models", {}))
    slots = events.get("suites", [])
    by_threshold = {t: {"expected": 0, "matched": {m: 0 for m in models}}
                    for t in grid}

    for suite in slots:
        for slot in suite.get("slots", []):
            expected = slot.get("expected") or []
            if not expected:
                continue
            duration = float(slot["duration_s"])
            for t in by_threshold:
                by_threshold[t]["expected"] += 1
            for model in models:
                pairs = slot.get("events", {}).get(model, [])
                for t in grid:
                    kept = conv.replay_events(
                        pairs, (t, t), frame_seconds=frame_seconds)
                    hit_words = {
                        int(d["keyword_id"]) for d in kept
                        if -0.02 <= d["time_s"] <= duration + 0.02
                    }
                    if any(int(e["keyword_id"]) in hit_words for e in expected):
                        by_threshold[t]["matched"][model] += 1

    points = []
    for t in grid:
        expected = by_threshold[t]["expected"]
        if expected == 0:
            frr = 1.0
        else:
            worst = max(
                1.0 - by_threshold[t]["matched"][m] / expected for m in models
            )
            frr = worst
        points.append({"threshold": t, "worst_keyword_frr": frr})
    return {
        "schema": "kws-positive-frr-curve-v1",
        "models": models,
        "positive_slots": sum(
            len(s.get("slots", [])) for s in slots),
        "frame_seconds": frame_seconds,
        "replay_cooldown_frames": events.get("replay_cooldown_frames",
                                              conv.COOLDOWN_FRAMES),
        "points": points,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    events = json.loads(args.events.read_text(encoding="utf-8"))
    curve = frr_curve(events)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        (json.dumps(curve, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    print(json.dumps(curve["points"][:3], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
