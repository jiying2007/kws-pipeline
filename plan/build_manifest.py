#!/usr/bin/env python3
"""Build a validated dataset manifest from clip metadata (iteration plan W2).

  python3 plan/build_manifest.py \
      --metadata data/collection/metadata.jsonl \
      --root data/collection \
      --out data/manifest.jsonl \
      --check-out data/manifest-check.json

Input rows follow plan/data-collection-protocol.md. `path` is resolved
relative to --root. The builder computes pcm_sha256 (and duration_s for
.wav / 16 kHz mono s16le .pcm when absent), then runs eval/manifest_check.py.

Exit 0 when every clip resolved and the isolation check passed, 1 otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import manifest_check as mc  # noqa: E402

GROUP_HINTS = ("speaker_id", "source_id", "room_id")
RAW_PCM_BYTES_PER_SECOND = 16000 * 2


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def wav_duration_s(data: bytes) -> float | None:
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    byte_rate = None
    data_size = None
    offset = 12
    while offset + 8 <= len(data):
        chunk_id = data[offset:offset + 4]
        chunk_size = struct.unpack_from("<I", data, offset + 4)[0]
        body = offset + 8
        if chunk_id == b"fmt " and chunk_size >= 12 and body + 12 <= len(data):
            byte_rate = struct.unpack_from("<I", data, body + 8)[0]
        elif chunk_id == b"data":
            data_size = min(chunk_size, max(len(data) - body, 0))
            break
        offset = body + chunk_size + (chunk_size & 1)
    if not byte_rate or data_size is None:
        return None
    return data_size / byte_rate


def pcm_duration_s(data: bytes) -> float:
    return len(data) / RAW_PCM_BYTES_PER_SECOND


def build_rows(metadata_rows: list[dict], root: pathlib.Path,
               allow_absolute: bool = False) -> tuple[list[dict], list[str], list[str]]:
    rows: list[dict] = []
    errors: list[str] = []
    warnings: list[str] = []
    for index, meta in enumerate(metadata_rows):
        item_id = meta.get("id")
        if not isinstance(item_id, str) or not item_id:
            errors.append(f"row {index}: missing id")
            continue
        raw_path = meta.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            errors.append(f"{item_id}: missing path")
            continue
        normalized = raw_path.replace("\\", "/")
        rel = pathlib.PurePosixPath(normalized)
        is_absolute = (rel.is_absolute() or normalized.startswith("//")
                       or (len(normalized) > 1 and normalized[1] == ":"))
        if is_absolute and not allow_absolute:
            errors.append(f"{item_id}: absolute path not allowed: {raw_path}")
            continue
        file_path = pathlib.Path(raw_path) if is_absolute else root / raw_path
        if not file_path.is_file():
            errors.append(f"{item_id}: file not found: {raw_path}")
            continue
        digest = sha256_file(file_path)
        declared = meta.get("pcm_sha256")
        if declared is not None and declared != digest:
            errors.append(
                f"{item_id}: pcm_sha256 mismatch "
                f"(declared {str(declared)[:12]}..., actual {digest[:12]}...)"
            )
            continue
        row = dict(meta)
        row["path"] = rel.as_posix()
        row["pcm_sha256"] = digest
        if row.get("duration_s") is None:
            suffix = file_path.suffix.lower()
            if suffix == ".wav":
                duration = wav_duration_s(file_path.read_bytes())
            elif suffix == ".pcm":
                duration = pcm_duration_s(file_path.read_bytes())
            else:
                duration = None
            if duration is not None:
                row["duration_s"] = round(duration, 6)
        missing = [field for field in GROUP_HINTS if not row.get(field)]
        if missing:
            warnings.append(f"{item_id}: missing {','.join(missing)}")
        rows.append(row)
    return rows, errors, warnings


def build(metadata_path: pathlib.Path, root: pathlib.Path, out_path: pathlib.Path,
          check_out: pathlib.Path | None = None,
          allow_absolute: bool = False) -> dict:
    metadata_rows = mc.load_jsonl(pathlib.Path(metadata_path))
    rows, errors, warnings = build_rows(metadata_rows, pathlib.Path(root),
                                        allow_absolute)
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )
    out_path.write_text(text, encoding="utf-8")
    check = mc.check_manifest(rows)
    report = {
        "schema": "kws-manifest-build-v1",
        "metadata": str(metadata_path),
        "root": str(root),
        "manifest": str(out_path),
        "rows": len(rows),
        "counts": check["counts"],
        "errors": errors + check["errors"],
        "warnings": warnings,
        "check": check,
        "valid": not errors and check["valid"],
    }
    if check_out is not None:
        check_out = pathlib.Path(check_out)
        check_out.parent.mkdir(parents=True, exist_ok=True)
        check_out.write_text(
            json.dumps(check, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--check-out", default=None)
    parser.add_argument("--allow-absolute", action="store_true")
    args = parser.parse_args(argv)
    report = build(pathlib.Path(args.metadata), pathlib.Path(args.root),
                   pathlib.Path(args.out),
                   pathlib.Path(args.check_out) if args.check_out else None,
                   args.allow_absolute)
    print(json.dumps({
        "rows": report["rows"],
        "counts": report["counts"],
        "valid": report["valid"],
        "errors": report["errors"][:5],
        "warnings": report["warnings"][:5],
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
