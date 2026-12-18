#!/usr/bin/env python3
"""Compute negative exposure needed for an upper-bounded FAR target."""
from __future__ import annotations

import argparse
import json
import math


SCHEMA = "kws-negative-exposure-budget-v1"


def poisson_cdf(count: int, lam: float) -> float:
    """P(X <= count) for X ~ Poisson(lam)."""
    if lam <= 0.0:
        return 1.0
    term = math.exp(-lam)
    total = term
    for index in range(1, count + 1):
        term *= lam / index
        total += term
    return total


def poisson_upper_count(count: int, confidence: float) -> float:
    """Upper Poisson mean with 1 - confidence tail above ``count``."""
    if isinstance(count, bool) or count < 0:
        raise ValueError("false-alarm count must be a non-negative integer")
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")
    alpha = 1.0 - confidence
    low = 0.0
    high = max(1.0, float(count + 1))
    while poisson_cdf(count, high) > alpha:
        high *= 2.0
        if high > 1.0e12:
            raise ValueError("Poisson upper bound search did not converge")
    for _ in range(200):
        mid = (low + high) / 2.0
        if poisson_cdf(count, mid) > alpha:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def required_hours(count: int, far_per_hour: float, confidence: float = 0.95) -> float:
    """Hours of negative exposure needed for a one-sided FAR upper bound."""
    if not math.isfinite(far_per_hour) or far_per_hour <= 0.0:
        raise ValueError("far_per_hour must be finite and positive")
    return poisson_upper_count(count, confidence) / far_per_hour


def build_report(counts, far_per_hour: float, confidence: float) -> dict:
    return {
        "schema": SCHEMA,
        "far_per_hour": far_per_hour,
        "confidence": confidence,
        "exposure": [
            {
                "false_alarms": count,
                "poisson_upper_count": poisson_upper_count(count, confidence),
                "required_negative_hours": required_hours(count, far_per_hour, confidence),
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
