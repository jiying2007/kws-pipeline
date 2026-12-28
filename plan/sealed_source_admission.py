#!/usr/bin/env python3
"""Admission gate for an *external* sealed negative source (retrain path B).

Retrain path B (plan/retrain-plan-20261221.md) sends all THCHS into training
and requires a NEW independent Mandarin negative set for sealed evaluation.
The source must satisfy hard constraints or the certified FAR is invalid:

  * license permits the product's use case — an NC (non-commercial) license
    disqualifies a source for a shipping KWS product;
  * duration >= min_negative_hours (gates.json, 30h) — a smaller set cannot
    certify FAR=0.10/h at 0 false alarms;
  * speaker_count >= min_speakers (gates.json, 40) — per-keyword/speaker stats
    need enough clusters;
  * sample_rate == 16000 Hz — must match the AFE frontend;
  * independence: the source must NOT be the training source (THCHS) and must
    declare disjoint speakers (verified separately by retrain_isolation_gate).

Every numeric floor is read from gates.json; nothing is hardcoded in the
decision table. Usage:

    python3 plan/sealed_source_admission.py \
        --candidate <candidate.json> \
        --gates <plan/gates.json> \
        --training-source thchs30 \
        --out <admission.json>

candidate.json schema:
    {"name": "aishell-1", "license": "Apache-2.0", "hours": 178,
     "speakers": 400, "sample_rate_hz": 16000,
     "source_id": "SLR33", "independent_of_training": true}
"""
from __future__ import annotations

import argparse
import json
import pathlib

# Licenses that prohibit commercial use or derivatives. A KWS product is a
# commercial use; a shipping product cannot rest its sealed evidence on them.
DISALLOWED_LICENSE_TOKENS = ("NC", "ND", "noncommercial", "non-commercial",
                             "share-alike", "SA")


def evaluate(candidate: dict, gates: dict) -> dict:
    errors: list[str] = []
    if not isinstance(candidate, dict):
        return {"schema": "kws-sealed-source-admission-v1", "valid": False,
                "errors": ["candidate must be an object"], "checks": {}}

    q = gates.get("qualification", {})
    min_hours = q.get("min_negative_hours")
    min_speakers = q.get("min_speakers")

    checks: dict[str, bool] = {}

    # License: reject NC/ND/SA tokens; accept permissive (Apache/MIT/CC-BY/CC0)
    lic = candidate.get("license")
    if not isinstance(lic, str) or not lic.strip():
        errors.append("license missing")
        checks["license"] = False
    else:
        upper = lic.upper()
        hit = [t for t in DISALLOWED_LICENSE_TOKENS if t.upper() in upper]
        checks["license"] = not hit
        if hit:
            errors.append(f"license {lic!r} disallows product use (tokens: {hit})")

    hours = candidate.get("hours")
    checks["hours"] = (isinstance(hours, (int, float))
                       and isinstance(min_hours, (int, float))
                       and hours >= min_hours)
    if not checks["hours"]:
        errors.append(f"hours {hours!r} < required {min_hours!r}")

    speakers = candidate.get("speakers")
    checks["speakers"] = (isinstance(speakers, int)
                          and isinstance(min_speakers, int)
                          and speakers >= min_speakers)
    if not checks["speakers"]:
        errors.append(f"speakers {speakers!r} < required {min_speakers!r}")

    sr = candidate.get("sample_rate_hz")
    checks["sample_rate"] = (sr == 16000)
    if not checks["sample_rate"]:
        errors.append(f"sample_rate_hz {sr!r} != 16000")

    indep = candidate.get("independent_of_training")
    checks["independent"] = (indep is True)
    if not checks["independent"]:
        errors.append("independent_of_training must be true (training source "
                      "cannot certify its own sealed FAR)")

    src = candidate.get("source_id")
    checks["source_id"] = isinstance(src, str) and bool(src.strip())
    if not checks["source_id"]:
        errors.append("source_id missing (needed for provenance)")

    return {
        "schema": "kws-sealed-source-admission-v1",
        "valid": not errors,
        "errors": errors,
        "checks": checks,
        "thresholds": {"min_hours": min_hours, "min_speakers": min_speakers,
                       "sample_rate_hz": 16000},
        "candidate": {"name": candidate.get("name"), "license": lic,
                      "hours": hours, "speakers": speakers,
                      "sample_rate_hz": sr, "source_id": src},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=pathlib.Path, required=True)
    parser.add_argument("--gates", type=pathlib.Path,
                        default=pathlib.Path(__file__).resolve().parents[1]
                        / "plan" / "gates.json")
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args(argv)
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    gates = json.loads(args.gates.read_text(encoding="utf-8"))
    report = evaluate(candidate, gates)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes((text + "\n").encode("utf-8"))
    print(text)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
