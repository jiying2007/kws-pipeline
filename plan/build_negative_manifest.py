#!/usr/bin/env python3
"""Build a generic negative manifest (speaker_id + relative wav path) from a
WAV directory whose filenames encode the speaker as a prefix.

Used to feed plan/export_negative_events.py for any new negative corpus.
For HI-MIA, the speaker is the filename prefix before the first '_'.

    python3 plan/build_negative_manifest.py \
        --wav-dir <dir with *.wav> \
        --speakers <speaker-split.json> --split holdout \
        --out <manifest.jsonl>

If --speakers is omitted, all WAVs are included.
"""
from __future__ import annotations

import argparse
import json
import pathlib


def speaker_of(path: pathlib.Path) -> str:
    return path.stem.split("_")[0]


def build_rows(wav_dir: pathlib.Path,
               allow: set[str] | None = None) -> list[dict]:
    rows = []
    for path in sorted(wav_dir.glob("*.wav")):
        spk = speaker_of(path)
        if allow is not None and spk not in allow:
            continue
        rows.append({
            "id": path.stem,
            "speaker_id": spk,
            "path": path.name,
            "expected": [],
        })
    if not rows:
        raise ValueError("no wav files selected")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav-dir", type=pathlib.Path, required=True)
    parser.add_argument("--speakers", type=pathlib.Path, default=None,
                        help="speaker-split.json with holdout_speakers/train_speakers")
    parser.add_argument("--split", default="holdout",
                        help="key in speaker-split.json (default: holdout)")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    allow = None
    if args.speakers is not None:
        data = json.loads(args.speakers.read_text(encoding="utf-8"))
        key = args.split + "_speakers"
        if key not in data:
            raise ValueError(f"no {key} in {args.speakers}")
        allow = set(data[key])

    rows = build_rows(args.wav_dir, allow)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)).encode("utf-8")
    )
    print(f"wrote {len(rows)} rows, {len(set(r['speaker_id'] for r in rows))} speakers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
