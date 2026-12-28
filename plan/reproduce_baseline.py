#!/usr/bin/env python3
"""One-command baseline reproduction for an IFORD replay report.

Chains: report -> references/detections -> summary -> FRR@FAR curve.

  python3 plan/reproduce_baseline.py \
      --report build/iford-audit29/continuous.json \
      --mode continuous --out-dir build/baseline-44b --target-far 0.10
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import iford_report_adapter as adapter  # noqa: E402
import iteration_report as ir  # noqa: E402
import score_events as se  # noqa: E402


def reproduce(report_path: pathlib.Path, mode: str, out_dir: pathlib.Path,
              target_far: float) -> dict:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    references, detections, meta = adapter.convert(report, mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "references.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in references) + "\n",
        encoding="utf-8",
    )
    (out_dir / "detections.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in detections) + "\n",
        encoding="utf-8",
    )
    summary, _, _ = ir._evaluate(references, detections, 150.0, 500.0)
    # Curve over confidence thresholds (only when the report carries confidence).
    recordings, validated, pre_s, post_s = ir._validate(
        references, detections, 150.0, 500.0
    )
    scores = sorted(
        {item["confidence"] for items in validated.values() for item in items},
        reverse=True,
    )
    points = []
    for threshold in [None] + scores:
        filtered = ir._filter_threshold(validated, threshold)
        point_summary, _, _ = se.score(recordings, filtered, pre_s, post_s)
        points.append(
            {
                "threshold": threshold,
                "worst_keyword_frr": max(
                    (stats["frr"] for stats in point_summary["per_keyword"].values()
                     if stats["expected"]),
                    default=0.0,
                ),
                "negative_far_per_hour":
                    point_summary["negative_recording_far_per_hour"],
                "p95_post_end_latency_ms":
                    point_summary["p95_post_end_latency_ms"],
            }
        )
    feasible = [
        point for point in points
        if point["negative_far_per_hour"] is not None
        and point["negative_far_per_hour"] <= target_far
    ]
    selected = min(
        feasible,
        key=lambda point: (point["worst_keyword_frr"],
                           point["p95_post_end_latency_ms"]),
    ) if feasible else None
    result = {
        "schema": "kws-baseline-reproduction-v1",
        "report": str(report_path),
        "mode": mode,
        "adapter": meta,
        "target_far_per_hour": target_far,
        "summary": summary,
        "curve": points,
        "selected": selected,
    }
    (out_dir / "baseline-reproduction.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True)
    parser.add_argument("--mode", default="continuous")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--target-far", type=float, default=0.10)
    args = parser.parse_args(argv)
    result = reproduce(pathlib.Path(args.report), args.mode,
                       pathlib.Path(args.out_dir), args.target_far)
    summary = result["summary"]
    print(json.dumps({
        "slots": result["adapter"]["slots"],
        "positive_slots": result["adapter"]["positive_slots"],
        "negative_slots": result["adapter"]["negative_slots"],
        "expected": summary["expected"],
        "matched": summary["matched"],
        "worst_keyword_frr": summary["worst_keyword_frr"],
        "negative_far_per_hour": summary["negative_recording_far_per_hour"],
        "negative_far_upper95_per_hour":
            summary["negative_recording_far_upper_95_per_hour"],
        "p95_post_end_latency_ms": summary["p95_post_end_latency_ms"],
        "selected": result["selected"],
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
