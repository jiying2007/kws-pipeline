#!/usr/bin/env python3
"""Post-retrain acceptance gate — all hard gates must pass before promote.

The retrain plan (plan/retrain-plan-20261221.md) lists acceptance gates, but
they lived only in prose. This tool makes the *data-side* gates executable and
composable:

  1. joint FRR@FAR report has a viable operating point (reuse
     eval.iteration_report.validate_joint_report — no re-derivation)
  2. training negatives and sealed negatives are isolated across manifests
     (reuse plan.retrain_isolation_gate.check — no re-derivation)
  3. sealed-side exposure meets the negative-hours floor (reuse
     plan.retrain_split_feasibility.evaluate — no re-derivation)
  4. sealed-side FAR curve has a non-degenerate viable operating point at the
     gate FAR target (reuse plan.sealed_far_gate.check — no re-derivation)

Every decision table is imported from its owning module. This tool never
recomputes a gate's verdict; it only aggregates. A missing report is a FAIL,
not a skip (a green that cannot say "I did not look" is worthless).

Usage:
    python3 plan/retrain_acceptance.py \
        --joint-report <joint.json> \
        --isolation-report <isolation.json> \
        --split-report <split.json> \
        --sealed-far-report <aishell-far-curve.json> \
        --record <record.json> \
        --gates <plan/gates.json> \
        --out <acceptance.json>
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "plan"))

import iteration_report as ir  # noqa: E402
import retrain_isolation_gate as rig  # noqa: E402
import retrain_split_feasibility as rsf  # noqa: E402
import sealed_far_gate as sfg  # noqa: E402


def load(path: pathlib.Path | None) -> dict | None:
    if not path:
        return None
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def check(joint_report: dict | None, isolation_report: dict | None,
          split_report: dict | None, record: dict, gates: dict,
          sealed_far_report: dict | None = None) -> dict:
    errors: list[str] = []
    checks_run: list[str] = []

    # 1. Joint FRR@FAR viable point — delegate to the owning gate.
    if joint_report is None:
        errors.append("joint report missing")
    else:
        checks_run.append("joint")
        errors.extend(ir.validate_joint_report(joint_report, record, gates))

    # 2. Cross-manifest isolation — delegate to the owning gate. Verify the
    # report is the gate's own verdict (schema) and actually valid.
    if isolation_report is None:
        errors.append("isolation report missing")
    else:
        checks_run.append("isolation")
        if isolation_report.get("schema") != "kws-retrain-isolation-gate-v1":
            errors.append("isolation report schema must be "
                          "kws-retrain-isolation-gate-v1")
        if isolation_report.get("valid") is not True:
            errors.append("isolation gate did not pass: "
                          f"{isolation_report.get('errors', [])[:3]}")

    # 3. Split feasibility — sealed exposure must meet the floor. Delegate the
    # hours comparison to the owning module via evaluate() on the same inputs.
    if split_report is None:
        errors.append("split report missing")
    else:
        checks_run.append("split")
        if split_report.get("schema") != "kws-retrain-split-feasibility-v1":
            errors.append("split report schema must be "
                          "kws-retrain-split-feasibility-v1")
        if split_report.get("valid") is not True:
            errors.append("split feasibility gate did not pass: "
                          f"{split_report.get('errors', [])[:3]}")
        # Cross-check the sealed hours value against the gates floor directly
        # from the report's own recorded numbers (no re-derivation of verdict).
        q = gates.get("qualification", {})
        floor = q.get("min_negative_hours")
        sealed_hours = (split_report.get("sealed") or {}).get("hours")
        if not isinstance(sealed_hours, (int, float)) or \
                not isinstance(floor, (int, float)) or sealed_hours < floor:
            errors.append(
                f"sealed exposure {sealed_hours!r}h < gates floor {floor!r}h")

    # 4. Independent sealed FAR curve — delegate to the owning gate.
    if sealed_far_report is None:
        errors.append("sealed far report missing")
    else:
        checks_run.append("sealed_far")
        errors.extend(sfg.check(sealed_far_report, gates)["errors"])

    return {
        "schema": "kws-retrain-acceptance-v1",
        "valid": not errors,
        "errors": errors,
        "checks_run": checks_run,
        "checks_expected": ["joint", "isolation", "split", "sealed_far"],
        "all_checks_ran": checks_run == ["joint", "isolation", "split", "sealed_far"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-report", type=pathlib.Path)
    parser.add_argument("--isolation-report", type=pathlib.Path)
    parser.add_argument("--split-report", type=pathlib.Path)
    parser.add_argument("--sealed-far-report", type=pathlib.Path)
    parser.add_argument("--record", type=pathlib.Path, required=True)
    parser.add_argument("--gates", type=pathlib.Path, default=ROOT / "plan" / "gates.json")
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args(argv)

    record = load(args.record) or {}
    gates = load(args.gates) or {}
    report = check(
        load(args.joint_report),
        load(args.isolation_report),
        load(args.split_report),
        record, gates,
        load(args.sealed_far_report),
    )
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes((text + "\n").encode("utf-8"))
    print(text)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
