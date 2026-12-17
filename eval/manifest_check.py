#!/usr/bin/env python3
"""Group-aware dataset manifest isolation check (iteration plan week 2).

Checks a JSONL manifest where each row describes one audio item:

  {"id": "...", "split": "train|dev|sealed", "pcm_sha256": "...",
   "speaker_id": "...", "source_id": "...", "room_id": "...", "engine": "..."}

Rules:
  * required: id, split, pcm_sha256 (64 hex)
  * split in {train, dev, sealed}
  * speaker_id / source_id / room_id / engine must each belong to exactly one split
  * the same pcm_sha256 must not appear in more than one split

Exit code 0 when clean, 1 when violations are found.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import defaultdict

GROUP_FIELDS = ("speaker_id", "source_id", "room_id")
SPLITS = ("train", "dev", "sealed")


def load_jsonl(path: pathlib.Path) -> list[dict]:
    rows: list[dict] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: expected JSON object")
        rows.append(row)
    return rows


def check_manifest(rows: list[dict]) -> dict:
    errors: list[str] = []
    seen_ids: set[str] = set()
    group_splits: dict[str, dict[str, set[str]]] = {
        field: defaultdict(set) for field in GROUP_FIELDS
    }
    hash_splits: dict[str, set[str]] = defaultdict(set)
    counts = {split: 0 for split in SPLITS}

    for index, row in enumerate(rows):
        item_id = row.get("id")
        split = row.get("split")
        digest = row.get("pcm_sha256")
        if not isinstance(item_id, str) or not item_id:
            errors.append(f"row {index}: missing id")
            continue
        if item_id in seen_ids:
            errors.append(f"duplicate id: {item_id}")
        seen_ids.add(item_id)
        if split not in SPLITS:
            errors.append(f"{item_id}: invalid split {split!r}")
            continue
        counts[split] += 1
        if not (isinstance(digest, str) and len(digest) == 64
                and all(ch in "0123456789abcdef" for ch in digest)):
            errors.append(f"{item_id}: pcm_sha256 must be 64-char lowercase hex")
        else:
            hash_splits[digest].add(split)
        for field in GROUP_FIELDS:
            value = row.get(field)
            if value is not None and str(value) != "":
                group_splits[field][str(value)].add(split)

    engine_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        engine = row.get("engine")
        if engine is not None and str(engine) != "" and row.get("split") in SPLITS:
            engine_splits[str(engine)].add(row["split"])
    engine_cross_split = [
        {"field": "engine", "value": value, "splits": sorted(splits)}
        for value, splits in sorted(engine_splits.items())
        if len(splits) > 1
    ]

    group_leaks: list[dict] = []
    for field, values in group_splits.items():
        for value, splits in sorted(values.items()):
            if len(splits) > 1:
                group_leaks.append(
                    {"field": field, "value": value, "splits": sorted(splits)}
                )
                errors.append(
                    f"{field}={value} crosses splits: {sorted(splits)}"
                )

    duplicate_leaks = [
        {"pcm_sha256": digest, "splits": sorted(splits)}
        for digest, splits in sorted(hash_splits.items())
        if len(splits) > 1
    ]
    for item in duplicate_leaks:
        errors.append(
            f"pcm_sha256 {item['pcm_sha256'][:12]}... crosses splits: {item['splits']}"
        )

    return {
        "schema": "kws-manifest-check-v1",
        "rows": len(rows),
        "counts": counts,
        "group_leaks": group_leaks,
        "engine_cross_split": engine_cross_split,
        "pcm_duplicate_leaks": duplicate_leaks,
        "errors": errors,
        "valid": not errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    report = check_manifest(load_jsonl(pathlib.Path(args.manifest)))
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        pathlib.Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
