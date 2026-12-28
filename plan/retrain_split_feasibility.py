#!/usr/bin/env python3
"""Speaker-level split feasibility gate for retraining.

The retrain plan (plan/retrain-plan-20261221.md) proposed "path A: split THCHS
60 speakers into 45 train / 15 sealed". That split is infeasible: sealed-side
exposure must be >= min_negative_hours (30h, plan/gates.json), and THCHS
speaker durations are highly skewed (0.014h..0.746h). Counting speakers is not
counting hours. 15 speakers yield only ~4.9h (worst) / ~10.5h (best), far below
the 30h exposure gate.

This tool enforces the constraint at the tool layer so an infeasible split can
never be recorded as valid. It computes exposure from *actual per-speaker
hours*, never from speaker counts.

Decision rule (all must hold):
  * sealed speakers and train speakers are disjoint
  * sum(sealed speaker hours) >= min_negative_hours
  * sum(train speaker hours) >= min_train_hours
  * len(train speakers) >= min_train_speakers

Usage:
    python3 plan/retrain_split_feasibility.py \
        --speaker-hours <speaker-hours.json> \
        --sealed-speakers <sealed-speakers.json> \
        --min-negative-hours 30 \
        --min-train-hours 5 --min-train-speakers 30 \
        --out <feasibility-report.json>

speaker-hours.json: {"A11": 0.623, "A12": 0.041, ...}  (hours, float)
sealed-speakers.json: ["A11", "A12", ...]  (list of speaker ids)
"""
from __future__ import annotations

import argparse
import json
import pathlib


def evaluate(speaker_hours: dict[str, float], sealed: list[str],
             min_negative_hours: float, min_train_hours: float,
             min_train_speakers: int) -> dict:
    """Evaluate a proposed speaker split. Pure function, no file I/O."""
    errors: list[str] = []
    if not speaker_hours:
        errors.append("speaker-hours is empty")
    if any(not isinstance(v, (int, float)) or v < 0 for v in speaker_hours.values()):
        errors.append("speaker-hours has non-numeric or negative values")

    sealed_set = set(sealed)
    if len(sealed_set) != len(sealed):
        errors.append("sealed-speakers contains duplicates")
    unknown = sorted(sealed_set - set(speaker_hours))
    if unknown:
        errors.append(f"sealed speakers absent from speaker-hours: {unknown[:10]}")

    sealed_hours = sum(speaker_hours.get(s, 0.0) for s in sealed_set)
    train_ids = sorted(set(speaker_hours) - sealed_set)
    train_hours = sum(speaker_hours[s] for s in train_ids)

    # Disjointness is by construction here (train = complement), but record it
    # explicitly so a caller swapping the inputs cannot hide an overlap.
    overlap = sorted(sealed_set & set(train_ids))
    if overlap:
        errors.append(f"train/sealed speaker overlap: {overlap[:10]}")

    hours_ok = sealed_hours >= min_negative_hours
    if not hours_ok:
        errors.append(
            f"sealed exposure {sealed_hours:.3f}h < {min_negative_hours}h "
            f"({len(sealed_set)} speakers)")

    train_hours_ok = train_hours >= min_train_hours
    if not train_hours_ok:
        errors.append(
            f"train exposure {train_hours:.3f}h < {min_train_hours}h")

    train_count_ok = len(train_ids) >= min_train_speakers
    if not train_count_ok:
        errors.append(
            f"train speakers {len(train_ids)} < {min_train_speakers}")

    return {
        "schema": "kws-retrain-split-feasibility-v1",
        "valid": not errors,
        "errors": errors,
        "sealed": {
            "speakers": len(sealed_set),
            "hours": round(sealed_hours, 4),
            "min_hours": min_negative_hours,
            "hours_ok": hours_ok,
        },
        "train": {
            "speakers": len(train_ids),
            "hours": round(train_hours, 4),
            "min_hours": min_train_hours,
            "min_speakers": min_train_speakers,
            "hours_ok": train_hours_ok,
            "speakers_ok": train_count_ok,
        },
    }


def min_speakers_for_hours(speaker_hours: dict[str, float],
                           target_hours: float) -> dict:
    """Greedy: fewest top-duration speakers whose summed hours >= target."""
    ranked = sorted(speaker_hours.items(), key=lambda kv: kv[1], reverse=True)
    acc = 0.0
    chosen: list[str] = []
    for sid, hours in ranked:
        acc += hours
        chosen.append(sid)
        if acc >= target_hours:
            break
    return {
        "target_hours": target_hours,
        "speakers_needed": len(chosen),
        "hours_reached": round(acc, 4),
        "reached": acc >= target_hours,
        "train_speakers_left": len(speaker_hours) - len(chosen),
        "train_hours_left": round(sum(speaker_hours.values()) - acc, 4),
        "chosen_speakers": sorted(chosen),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speaker-hours", type=pathlib.Path, required=True)
    parser.add_argument("--sealed-speakers", type=pathlib.Path, required=True)
    parser.add_argument("--min-negative-hours", type=float, default=30.0)
    parser.add_argument("--min-train-hours", type=float, default=5.0)
    parser.add_argument("--min-train-speakers", type=int, default=30)
    parser.add_argument("--solve", action="store_true",
                        help="also report fewest speakers to reach sealed target")
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    speaker_hours = json.loads(args.speaker_hours.read_text(encoding="utf-8"))
    sealed = json.loads(args.sealed_speakers.read_text(encoding="utf-8"))
    if not isinstance(speaker_hours, dict) or not isinstance(sealed, list):
        raise SystemExit("speaker-hours must be an object, sealed-speakers a list")

    report = evaluate(speaker_hours, sealed, args.min_negative_hours,
                      args.min_train_hours, args.min_train_speakers)
    if args.solve:
        report["solve"] = min_speakers_for_hours(speaker_hours,
                                                 args.min_negative_hours)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes((text + "\n").encode("utf-8"))
    print(text)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
