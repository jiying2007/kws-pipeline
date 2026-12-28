#!/usr/bin/env python3
"""Build a SEALED negative manifest from the extracted AISHELL-1 corpus.

AISHELL-1 (OpenSLR 33, Apache-2.0, 178h, 400 speakers, 16 kHz mono PCM16) is
the independent Mandarin negative source for retrain path B. All THCHS-30 goes
into training, so the sealed FAR evidence must come from a disjoint source.

This tool walks the extracted wav-flat tree (`train/S####/*.wav`), validates
every WAV is 16 kHz mono PCM16, and emits a speaker-labelled manifest whose
rows are compatible with both:

  * plan/export_negative_events.py  -> speaker_id + path (relative to wav-root)
                                       + empty expected
  * plan/retrain_isolation_gate.py  -> speaker_id + pcm_sha256 + source_id
                                       + room_id

Speaker ids are namespaced with `aishell-` so they can never collide with
THCHS (`A##`) or HI-MIA (`himia-####`) speakers. `pcm_sha256` identifies the
audio payload for cross-manifest isolation. `wav_sha256` identifies the input
file. WAVs with no frames do not contribute to the manifest or exposure.

Also emits a per-speaker hours map (float hours) for
plan/retrain_split_feasibility.py and a transcript keyword-screening summary
when --transcript is given.

Usage:
    python3 plan/build_aishell_sealed_manifest.py \
        --wav-root <...>/aishell1-20261222/wav-flat \
        --transcript <...>/data_aishell/transcript/aishell_transcript_v0.8.txt \
        --out <sealed-manifest.jsonl> \
        --speaker-hours-out <aishell-speaker-hours.json> \
        --summary-out <aishell-sealed-summary.json>
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import wave
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tools.corpus_identity import inspect_pcm16_wav

SOURCE_ID = "openslr-33-aishell1"
ROOM_ID = "aishell1-room"
SPLIT = "sealed"
SPEAKER_PREFIX = "aishell-"
KEYWORD_SCREEN = ("你好小窝", "小窝小窝", "小窝", "你好")


def screen_transcript(path: pathlib.Path) -> dict:
    hits = defaultdict(int)
    lines = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        lines += 1
        text = line.split(" ", 1)[1] if " " in line else line
        compact = text.replace(" ", "")
        for kw in KEYWORD_SCREEN:
            if kw in compact:
                hits[kw] += 1
    return {"lines": lines, "keyword_hits": dict(hits)}


def build(wav_root: pathlib.Path, *, excluded_empty: list[str] | None = None) -> tuple[list[dict], dict]:
    if not wav_root.is_dir():
        raise ValueError(f"wav root not found: {wav_root}")
    rows: list[dict] = []
    speaker_hours: dict[str, float] = defaultdict(float)
    wavs = sorted(wav_root.glob("*/*/*.wav"))
    if not wavs:
        raise ValueError(f"no wav files under {wav_root} (expected train/S####/*.wav)")
    for path in wavs:
        with wave.open(str(path), "rb") as wav:
            params = wav.getparams()
            if params[:3] != (1, 2, 16000):
                raise ValueError(f"not 16k mono PCM16: {path} ({params[:3]})")
            empty = wav.getnframes() == 0
        rel = path.relative_to(wav_root).as_posix()
        if empty:
            if excluded_empty is not None:
                excluded_empty.append(rel)
            continue
        audio = inspect_pcm16_wav(path)
        raw_spk = path.parent.name
        spk = SPEAKER_PREFIX + raw_spk
        rows.append({
            "id": path.stem,
            "speaker_id": spk,
            "path": rel,
            "pcm_sha256": audio["pcm_sha256"],
            "wav_sha256": audio["file_sha256"],
            "source_id": SOURCE_ID,
            "room_id": ROOM_ID,
            "split": SPLIT,
            "expected": [],
        })
        speaker_hours[spk] += audio["duration_s"] / 3600.0
    if not rows:
        raise ValueError(f"no nonempty WAVs under {wav_root}")
    return rows, {k: round(v, 6) for k, v in sorted(speaker_hours.items())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav-root", type=pathlib.Path, required=True)
    parser.add_argument("--transcript", type=pathlib.Path, default=None)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--speaker-hours-out", type=pathlib.Path, required=True)
    parser.add_argument("--summary-out", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)

    excluded_empty = []
    rows, speaker_hours = build(args.wav_root, excluded_empty=excluded_empty)
    total_hours = round(sum(speaker_hours.values()), 4)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)).encode("utf-8")
    )
    args.speaker_hours_out.parent.mkdir(parents=True, exist_ok=True)
    args.speaker_hours_out.write_bytes(
        (json.dumps(speaker_hours, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    summary = {
        "schema": "kws-aishell-sealed-manifest-v1",
        "source_id": SOURCE_ID,
        "license": "Apache-2.0",
        "split": SPLIT,
        "wav_count": len(rows),
        "empty_wav_count": len(excluded_empty),
        "speaker_count": len(speaker_hours),
        "total_hours": total_hours,
        "sample_rate_hz": 16000,
        "channels": 1,
        "sample_width_bytes": 2,
        "unique_pcm_sha256": len({r["pcm_sha256"] for r in rows}),
    }
    if args.transcript is not None:
        summary["transcript_screen"] = screen_transcript(args.transcript)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_bytes(
        (json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
