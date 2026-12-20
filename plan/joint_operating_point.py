#!/usr/bin/env python3
"""Joint FRR@FAR analysis: align a positive FRR curve (from
``eval/iteration_report.py curve``) with a negative FAR curve (from
``plan/negative57_far_curve.py``) on the shared confidence-threshold axis.

Both axes are the model's first-stage softmax confidence, so a threshold t
can be evaluated for FRR (positive side) and FAR (negative side) together.
A threshold is viable only if FAR<=target, FAR 95% upper bound<=target,
threshold is non-degenerate (<= max observed negative score), and FRR<=target.

Run on 41 with .venv-kws44 and PYTHONPATH=$PWD:

    python3 plan/joint_operating_point.py \
        --events <negative-events.json> \
        --positive-curve <baseline-56-conf/curve.json> \
        --out <joint-report.json>
"""
from __future__ import annotations

import argparse
import json
import pathlib

import convert_negative57_events as conv
import iteration_report as ir
import negative57_far_curve as nfc
import score_events as se

DEFAULT_GRID = (
    0.70, 0.80, 0.85, 0.90, 0.92, 0.94, 0.945, 0.95,
    0.955, 0.96, 0.965, 0.97, 0.98, 1.0,
)


def positive_frr_curve(curve: dict) -> list[tuple[float, float]]:
    """Return sorted (threshold, worst_keyword_frr) points with a threshold."""
    rows = [(float(p["threshold"]), float(p["worst_keyword_frr"]))
            for p in curve.get("points", [])
            if p.get("threshold") is not None]
    return sorted(rows)


def frr_at(rows: list[tuple[float, float]], max_t: float, t: float) -> float:
    """FRR at threshold t: largest positive threshold <= t; 1.0 above max."""
    if t > max_t:
        return 1.0
    eligible = [frr for th, frr in rows if th <= t]
    return eligible[-1] if eligible else 1.0


def analyze(events: dict, positive: dict, *, target_far: float,
            target_frr: float, confidence: float,
            grid: tuple[float, ...] = DEFAULT_GRID) -> dict:
    hours = se.stream_hours(sum(int(s["samples"]) for s in events["streams"]))
    pos_rows = positive_frr_curve(positive)
    pos_max_t = pos_rows[-1][0] if pos_rows else None

    models = {}
    for model in sorted(events["models"]):
        scores = [float(e[2]) for s in events["streams"]
                  for e in s["events"].get(model, [])]
        max_score = max(scores) if scores else None
        points = []
        for t in grid:
            fa = sum(len(conv.replay_events(s["events"].get(model, []), (t, t)))
                     for s in events["streams"])
            far = fa / hours if hours > 0 else None
            upper = se.poisson_rate_upper_bound_per_hour(fa, hours, confidence=confidence)
            degenerate = bool(max_score is not None and t > max_score)
            frr = frr_at(pos_rows, pos_max_t if pos_max_t is not None else 0.0, t) \
                if pos_rows else 1.0
            viable = bool(not degenerate and far is not None
                          and far <= target_far and upper <= target_far
                          and frr <= target_frr)
            points.append({
                "threshold": t,
                "false_accepts": fa,
                "far_per_hour": far,
                "far_upper_per_hour": upper,
                "degenerate": degenerate,
                "worst_keyword_frr": frr,
                "joint_viable": viable,
            })
        viable_t = [p["threshold"] for p in points if p["joint_viable"]]
        models[model] = {
            "negative_max_score": max_score,
            "positive_max_threshold": pos_max_t,
            "points": points,
            "joint_viable_thresholds": viable_t,
            "status": "OK" if viable_t else "NO_OPERATING_POINT",
        }
    return {
        "schema": "kws-joint-frr-far-v1",
        "negative_hours": hours,
        "target_far_per_hour": target_far,
        "target_frr": target_frr,
        "confidence": confidence,
        "grid": list(grid),
        "models": models,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=pathlib.Path, required=True)
    parser.add_argument("--positive-curve", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--claim-out", type=pathlib.Path, default=None,
                        help="write joint_operating_point record claim (digest "
                             "computed by the gate's single implementation)")
    parser.add_argument("--target-far", type=float, default=0.10)
    parser.add_argument("--target-frr", type=float, default=0.05)
    parser.add_argument("--confidence", type=float, default=0.95)
    args = parser.parse_args()

    events = json.loads(args.events.read_text(encoding="utf-8"))
    positive = json.loads(args.positive_curve.read_text(encoding="utf-8"))
    report = analyze(events, positive, target_far=args.target_far,
                     target_frr=args.target_frr, confidence=args.confidence)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        (json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    if args.claim_out:
        claim = {
            "report_sha256": ir.joint_report_digest(report),
            "viable_model_count": sum(
                1 for v in report["models"].values()
                if v["joint_viable_thresholds"]),
            "total_model_count": len(report["models"]),
        }
        args.claim_out.parent.mkdir(parents=True, exist_ok=True)
        args.claim_out.write_bytes(
            (json.dumps(claim, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )
    print(json.dumps({m: v["status"] for m, v in report["models"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
