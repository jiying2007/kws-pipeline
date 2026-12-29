#!/usr/bin/env python3
"""Select a bounded, exposure-sufficient speaker subset for sealed FAR scoring.

Full AISHELL-1 sealed is 179h / 400 speakers. Scoring every clip through the 5
frozen ONNX models on CPU is expensive; the FAR exposure gate only needs
>= min_negative_hours (30h, plan/gates.json). This tool greedily picks the
fewest top-duration speakers whose summed hours reach the target, then emits
a manifest subset restricted to those speakers (preserving all isolation
fields so downstream gates still see the sealed provenance).

Usage:
    python3 plan/select_far_subset.py \
        --speaker-hours <aishell-speaker-hours.json> \
        --manifest <sealed-manifest.jsonl> \
        --target-hours 35 \
        --speakers-out <subset-speakers.json> \
        --manifest-out <subset-manifest.jsonl> \
        --summary-out <subset-summary.json>
"""
from __future__ import annotations

import argparse
import json
import pathlib


def select(speaker_hours: dict[str, float], target_hours: float) -> tuple[list[str], float]:
    if target_hours <= 0:
        raise ValueError("target_hours must be positive")
    ranked = sorted(speaker_hours.items(), key=lambda kv: kv[1], reverse=True)
    chosen: list[str] = []
    acc = 0.0
    for sid, hours in ranked:
        chosen.append(sid)
        acc += hours
        if acc >= target_hours:
            break
    if acc < target_hours:
        raise ValueError(f"only {acc:.4f}h available < target {target_hours}h")
    return sorted(chosen), round(acc, 4)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speaker-hours", type=pathlib.Path, required=True)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--target-hours", type=float, default=35.0)
    parser.add_argument("--speakers-out", type=pathlib.Path, required=True)
    parser.add_argument("--manifest-out", type=pathlib.Path, required=True)
    parser.add_argument("--summary-out", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)

    speaker_hours = json.loads(args.speaker_hours.read_text(encoding="utf-8"))
    chosen, hours = select(speaker_hours, args.target_hours)
    allow = set(chosen)
    rows = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.lstrip().startswith("#")]
    selected = [r for r in rows if r.get("speaker_id") in allow]
    if not selected:
        raise ValueError("no manifest rows selected")

    args.speakers_out.parent.mkdir(parents=True, exist_ok=True)
    args.speakers_out.write_bytes(
        (json.dumps(chosen, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_bytes(
        ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected)).encode("utf-8"))
    summary = {
        "schema": "kws-far-subset-v1",
        "target_hours": args.target_hours,
        "speakers": len(chosen),
        "hours": hours,
        "rows": len(selected),
        "source_rows": len(rows),
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_bytes(
        (json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
