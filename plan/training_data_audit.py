#!/usr/bin/env python3
"""Audit candidate audio sources for CTC retraining readiness.

Post-correction (plan/training-readiness-correction-20261222.md) the training
env is ready; the real blocker is data. `train_ctc.py` rows require:
  * audio path that exists on disk
  * target_ids / tokens (token names or ids) — maps a wake word to its token seq
  * identity fields (speaker_id/source_id/...) for split isolation

This tool scans manifest JSONL files and classifies each source as:
  READY      — has audio + target_ids on all rows
  NO_AUDIO   — has target_ids but audio files missing
  NO_TARGETS — label-based research manifest (label/kind/wav) with no token seq
  EMPTY/OTHER

A label-based manifest (label=1 "wake word") is NOT trainable: the label does
not say WHICH keyword (你好小窝 vs 小窝小窝), so it cannot produce target_ids.
This is the key finding: the 15k PCR02 audio clips are unlabeled for CTC.

Decision tables here are descriptive (classification), not a promote gate.
Usage:
    python3 plan/training_data_audit.py \
        --manifest <manifest.jsonl> --audio-base <dir> \
        --out <audit.json>
"""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import Counter

IDENTITY_FIELDS = ("speaker_id", "session_id", "source_id", "room_id", "device_id")


def audit(rows: list[dict], audio_base: pathlib.Path | None) -> dict:
    if not rows:
        return {"schema": "kws-training-data-audit-v1", "verdict": "EMPTY",
                "rows": 0, "errors": ["manifest is empty"]}

    has_targets = 0
    audio_exists = 0
    identity_ok = 0
    label_based = 0
    for r in rows:
        if isinstance(r.get("target_ids"), (list, str)) or isinstance(r.get("tokens"), (list, str)):
            has_targets += 1
        if "label" in r and "kind" in r and "target_ids" not in r and "tokens" not in r:
            label_based += 1
        # resolve audio path
        ap = r.get("audio") or r.get("wav") or r.get("path")
        if ap and audio_base:
            p = pathlib.Path(ap)
            if not p.is_absolute():
                p = audio_base / p
            if p.exists():
                audio_exists += 1
        elif ap and not audio_base:
            p = pathlib.Path(ap)
            if p.exists():
                audio_exists += 1
        if any(isinstance(r.get(f), str) and r[f] for f in IDENTITY_FIELDS):
            identity_ok += 1

    n = len(rows)
    if has_targets == 0:
        verdict = "NO_TARGETS" if label_based > 0 else "OTHER"
    elif has_targets < n:
        verdict = "PARTIAL_TARGETS"
    elif audio_exists == 0:
        verdict = "NO_AUDIO"
    elif audio_exists < n:
        verdict = "PARTIAL_AUDIO"
    else:
        verdict = "READY" if identity_ok > 0 else "READY_NO_IDENTITY"

    return {
        "schema": "kws-training-data-audit-v1",
        "verdict": verdict,
        "rows": n,
        "counts": {
            "has_targets": has_targets,
            "audio_exists": audio_exists,
            "identity_present": identity_ok,
            "label_based": label_based,
        },
        "trainable": verdict in ("READY", "READY_NO_IDENTITY"),
        "note": {
            "NO_TARGETS": "label/kind/wav research manifest; no keyword token seq — cannot train CTC",
            "NO_AUDIO": "has token targets but audio files missing on disk",
            "READY_NO_IDENTITY": "trainable but lacks identity fields — split isolation unverifiable",
        }.get(verdict, ""),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--audio-base", type=pathlib.Path, default=None)
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args(argv)
    rows = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.lstrip().startswith("#")]
    report = audit(rows, args.audio_base)
    report["manifest"] = str(args.manifest)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes((text + "\n").encode("utf-8"))
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
