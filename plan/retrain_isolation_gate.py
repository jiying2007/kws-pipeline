#!/usr/bin/env python3
"""Cross-manifest isolation gate for retraining data.

The decision to retrain (see plan/joint-paired-result-20261221.md) requires
adding natural-Mandarin negatives (THCHS-like) to training. The single biggest
risk is leakage between the *training* negative pool and the *sealed* negative
set used to certify FAR: if a speaker or PCM appears in both, the certified
FAR is optimistic and the whole evaluation collapses.

`eval/manifest_check.py` enforces isolation *within* one manifest (rows tagged
train/dev/sealed). This tool enforces isolation *across* separate manifests:

  * speaker_id must not overlap between training and sealed-eval manifests
  * pcm_sha256 must not overlap (when present)
  * source_id / room_id, when present, must not overlap either

A manifest row is one of:
  {"id": ..., "speaker_id": ..., "pcm_sha256": ..., "expected": []}

Rows with no speaker_id are rejected for the guarded side — an unlabeled
negative cannot be proven disjoint, so it must not be admitted.

Usage:
    python3 plan/retrain_isolation_gate.py \
        --train <train-negatives.jsonl> \
        --sealed <sealed-eval-negatives.jsonl> \
        --out <gate-report.json>

Exit 0 iff no overlap and both sides have speaker labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from collections import defaultdict

GROUP_FIELDS = ("speaker_id", "source_id", "room_id")


def load_jsonl(path: pathlib.Path) -> list[dict]:
    rows = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        row = json.loads(raw)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: expected JSON object")
        rows.append(row)
    return rows


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(train: list[dict], sealed: list[dict]) -> dict:
    errors: list[str] = []
    if not train:
        errors.append("train manifest is empty")
    if not sealed:
        errors.append("sealed manifest is empty")

    overlaps: dict[str, list[str]] = {}
    for field in GROUP_FIELDS:
        train_vals = {r[field] for r in train if isinstance(r.get(field), str) and r[field]}
        sealed_vals = {r[field] for r in sealed if isinstance(r.get(field), str) and r[field]}
        common = sorted(train_vals & sealed_vals)
        if common:
            overlaps[field] = common
            errors.append(f"{field} overlaps across train/sealed: {common[:10]}")

    train_missing = sum(1 for r in train
                        if not isinstance(r.get("speaker_id"), str) or not r["speaker_id"])
    sealed_missing = sum(1 for r in sealed
                         if not isinstance(r.get("speaker_id"), str) or not r["speaker_id"])
    if train_missing:
        errors.append(f"train has {train_missing} rows without speaker_id")
    if sealed_missing:
        errors.append(f"sealed has {sealed_missing} rows without speaker_id")

    for side, rows in (("train", train), ("sealed", sealed)):
        hashes = [r.get("pcm_sha256") for r in rows
                  if isinstance(r.get("pcm_sha256"), str)]
        bad = [h for h in hashes if len(h) != 64 or any(
            c not in "0123456789abcdef" for c in h)]
        if bad:
            errors.append(f"{side} has {len(bad)} malformed pcm_sha256")

    train_hashes = {r["pcm_sha256"] for r in train
                    if isinstance(r.get("pcm_sha256"), str) and len(r["pcm_sha256"]) == 64}
    sealed_hashes = {r["pcm_sha256"] for r in sealed
                     if isinstance(r.get("pcm_sha256"), str) and len(r["pcm_sha256"]) == 64}
    hash_overlap = sorted(train_hashes & sealed_hashes)
    if hash_overlap:
        errors.append(f"pcm_sha256 overlaps across train/sealed: {hash_overlap[:10]}")

    return {
        "schema": "kws-retrain-isolation-gate-v1",
        "valid": not errors,
        "errors": errors,
        "overlaps": overlaps,
        "pcm_hash_overlap_count": len(hash_overlap),
        "counts": {"train": len(train), "sealed": len(sealed)},
        "speakers": {
            "train": len({r.get("speaker_id") for r in train if r.get("speaker_id")}),
            "sealed": len({r.get("speaker_id") for r in sealed if r.get("speaker_id")}),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=pathlib.Path, required=True)
    parser.add_argument("--sealed", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    train = load_jsonl(args.train)
    sealed = load_jsonl(args.sealed)
    report = check(train, sealed)
    report["train_manifest_sha256"] = _sha256_file(args.train)
    report["sealed_manifest_sha256"] = _sha256_file(args.sealed)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes((text + "\n").encode("utf-8"))
    print(text)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
