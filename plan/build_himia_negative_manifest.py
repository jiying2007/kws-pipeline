#!/usr/bin/env python3
"""Build a DEV-NEG manifest from the HI-MIA-CW raw bundle on 41.

Run on 192.168.1.41 after extracting the bundle (do NOT extract under /tmp —
the root filesystem is full; use /vsdata scratch):

    mkdir -p /vsdata/leiwenjun/work/audio_process/_scratch/himia-neg-raw
    tar -xzf <repo>/build/himia-hardneg-20260928/source-bundles/\
himia-cw-data.tgz -C /vsdata/leiwenjun/work/audio_process/_scratch/himia-neg-raw

    python3 plan/build_himia_negative_manifest.py \
        --root /vsdata/leiwenjun/work/audio_process/_scratch/himia-neg-raw \
        --out <scratch>/metadata.jsonl

Then feed --out to plan/build_manifest.py and eval/manifest_check.py.
The generated rows use split=dev, speaker_id=himia-<prefix>, and a fixed
source_id/room_id so no speaker crosses splits.
"""
from __future__ import annotations

import argparse
import json
import pathlib

SOURCE_ID = "openslr-120-himia-cw"
ENGINE = "openslr120"
ROOM_ID = "himia-room"
SPLIT = "dev"


def build_rows(root: pathlib.Path, wav_dir: str = "16k_wav_file") -> list[dict]:
    base = root / wav_dir
    if not base.is_dir():
        raise ValueError(f"wav directory not found: {base}")
    rows = []
    for path in sorted(base.glob("*.wav")):
        prefix = path.stem.split("_")[0]
        rows.append({
            "id": path.stem,
            "path": path.relative_to(root).as_posix(),
            "split": SPLIT,
            "speaker_id": f"himia-{prefix}",
            "source_id": SOURCE_ID,
            "room_id": ROOM_ID,
            "engine": ENGINE,
            "expected": [],
        })
    if not rows:
        raise ValueError(f"no wav files under {base}")
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True,
                        help="directory containing the extracted 16k_wav_file/")
    parser.add_argument("--wav-dir", default="16k_wav_file")
    parser.add_argument("--out", required=True, help="metadata JSONL output path")
    args = parser.parse_args(argv)
    rows = build_rows(pathlib.Path(args.root), args.wav_dir)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
