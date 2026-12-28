#!/usr/bin/env python3
"""Attach pcm_sha256 (and optional source_id/room_id/split) to a WAV manifest.

plan/retrain_isolation_gate.py only checks PCM-byte overlap when *both* sides
carry pcm_sha256. Legacy manifests (e.g. the THCHS negative manifest) omit it,
so a green isolation verdict there could not actually say "I compared the
bytes". This tool enriches such a manifest in place of origin so the isolation
gate performs a real byte-level check.

Input rows: {"id", "speaker_id", "path", "expected", ...}
Output rows: same + {"pcm_sha256": <sha256 of PCM payload>,
                     "wav_sha256": <sha256 of WAV file bytes>, ...}

Usage:
    python3 plan/enrich_manifest_hashes.py \
        --manifest <in.jsonl> --wav-dir <dir containing row['path']> \
        --source-id openslr-18-thchs30 --room-id thchs30-room --split train \
        --out <enriched.jsonl>
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tools.corpus_identity import inspect_pcm16_wav


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--wav-dir", type=pathlib.Path, required=True)
    parser.add_argument("--source-id", default=None)
    parser.add_argument("--room-id", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)

    rows = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.lstrip().startswith("#")]
    out_rows = []
    for row in rows:
        wav = args.wav_dir / row["path"]
        if not wav.is_file():
            raise ValueError(f"missing wav: {wav}")
        identity = inspect_pcm16_wav(wav)
        enriched = dict(row)
        enriched["pcm_sha256"] = identity["pcm_sha256"]
        enriched["wav_sha256"] = identity["file_sha256"]
        if args.source_id is not None:
            enriched["source_id"] = args.source_id
        if args.room_id is not None:
            enriched["room_id"] = args.room_id
        if args.split is not None:
            enriched["split"] = args.split
        out_rows.append(enriched)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows)).encode("utf-8")
    )
    print(f"enriched {len(out_rows)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
