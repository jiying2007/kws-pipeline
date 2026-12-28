#!/usr/bin/env python3
"""Sealed-side FAR gate — bind the authoritative negative FAR curve to gates.

The operating-point verdict (OK / INSUFFICIENT_EXPOSURE / NO_OPERATING_POINT)
is produced solely by plan.negative57_far_curve.build_curve. This module never
re-derives that verdict; it verifies the report carries that gate's schema and
source-event binding, was produced on sufficient exposure at a gate-compliant
target FAR, and has a non-degenerate viable point for every evaluated model.

Usage:
    python3 plan/sealed_far_gate.py \
        --curve <aishell-far-curve.json> \
        --gates <plan/gates.json> \
        --out <sealed-far-gate.json>
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plan"))

import negative57_far_curve as nfc  # noqa: E402

SHA = re.compile(r"[0-9a-f]{64}\Z")


def check(report: dict | None, gates: dict) -> dict:
    errors: list[str] = []
    models_checked: list[str] = []
    if report is None:
        return {
            "schema": "kws-sealed-far-gate-v1",
            "valid": False,
            "errors": ["sealed far report missing"],
            "models_checked": [],
            "exposure_hours": None,
        }
    if report.get("schema") != nfc.SCHEMA:
        errors.append(f"sealed far report schema must be {nfc.SCHEMA}")
    digest = report.get("source_events_sha256")
    if not isinstance(digest, str) or SHA.fullmatch(digest) is None:
        errors.append("sealed far report missing source_events_sha256 binding")

    q = gates.get("qualification", {})
    floor = q.get("min_negative_hours")
    exposure = report.get("exposure_hours")
    if not isinstance(exposure, (int, float)) or \
            not isinstance(floor, (int, float)) or exposure < floor:
        errors.append(f"sealed exposure {exposure!r}h < gates floor {floor!r}h")

    far_max = q.get("far_per_hour_max")
    target = report.get("target_far_per_hour")
    if not isinstance(target, (int, float)) or \
            not isinstance(far_max, (int, float)) or target > far_max:
        errors.append(f"sealed target FAR {target!r}/h > gates max {far_max!r}/h")

    models = report.get("models")
    if not isinstance(models, dict) or not models:
        errors.append("sealed far report has no evaluated models")
    else:
        for model, verdict in sorted(models.items()):
            models_checked.append(model)
            status = verdict.get("status")
            if status != "OK":
                errors.append(f"sealed FAR model {model} status={status!r} "
                              "(no non-degenerate viable point)")
            # Consistency check against the authoritative point fields: a
            # forged status='OK' with only degenerate/exposure-limited points
            # cannot pass.
            points = verdict.get("points") or []
            viable = [p for p in points
                      if p.get("exposure_ok") is True
                      and p.get("degenerate") is False
                      and p.get("negative_far_per_hour") is not None
                      and p["negative_far_per_hour"] <= target]
            if not viable:
                errors.append(f"sealed FAR model {model} has no viable point")

    return {
        "schema": "kws-sealed-far-gate-v1",
        "valid": not errors,
        "errors": errors,
        "models_checked": models_checked,
        "exposure_hours": exposure,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curve", type=pathlib.Path, required=True)
    parser.add_argument("--gates", type=pathlib.Path,
                        default=ROOT / "plan" / "gates.json")
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args(argv)
    report = json.loads(args.curve.read_text(encoding="utf-8"))
    gates = json.loads(args.gates.read_text(encoding="utf-8"))
    result = check(report, gates)
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes((text + "\n").encode("utf-8"))
    print(text)
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
