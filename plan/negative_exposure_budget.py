#!/usr/bin/env python3
"""Compute negative exposure needed for an upper-bounded FAR target.

The Poisson tail inversion lives in eval/score_events.py so the budget
calculator and the evaluation gates cannot drift apart.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

EVAL = pathlib.Path(__file__).resolve().parents[1] / "eval"
if str(EVAL) not in sys.path:
    sys.path.insert(0, str(EVAL))

import score_events as se  # noqa: E402

SCHEMA = "kws-negative-exposure-budget-v1"

poisson_cdf = se.poisson_cdf


def poisson_upper_count(count: int, confidence: float = 0.95) -> float:
    return se.poisson_upper_count(count, confidence=confidence)


def required_hours(count: int, far_per_hour: float,
                   confidence: float = 0.95) -> float:
    return se.required_negative_hours(count, far_per_hour,
                                      confidence=confidence)


def build_report(counts, far_per_hour: float, confidence: float) -> dict:
    return {
        "schema": SCHEMA,
        "far_per_hour": far_per_hour,
        "confidence": confidence,
        "exposure": [
            {
                "false_alarms": count,
                "poisson_upper_count": poisson_upper_count(count, confidence),
                "required_negative_hours": required_hours(count, far_per_hour,
                                                          confidence),
            }
            for count in counts
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--far", type=float, default=0.1,
                        help="target FAR per hour (default: 0.1)")
    parser.add_argument("--confidence", type=float, default=0.95,
                        help="one-sided confidence (default: 0.95)")
    parser.add_argument("--false-alarms", type=int, nargs="+", default=[0, 1],
                        help="observed false-alarm counts (default: 0 1)")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args(argv)
    report = build_report(args.false_alarms, args.far, args.confidence)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"target_far_per_hour={args.far:g} confidence={args.confidence:g}")
        for row in report["exposure"]:
            print(f"false_alarms={row['false_alarms']} "
                  f"negative_hours>={row['required_negative_hours']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
