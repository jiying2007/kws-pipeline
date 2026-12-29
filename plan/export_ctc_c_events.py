#!/usr/bin/env python3
"""Export negative-event candidates from the C runtime (KWSP product path).

Complements plan/export_ctc_negative_events.py (Python TinyStreamingRNN
simulation).  The C runtime (src/kws.c + src/decoder.c, built as
kws_raw_stream) is the product deployment implementation: it decodes with a
CTC prefix trie and path-score confidence, NOT the Python bridge's
min-token-probability.  Use this tool when the FAR evidence must match the
shipped runtime.

Flow per invocation:
  1. rewrite the keywords TSV threshold column to --threshold (default 0.001,
     effectively "no threshold") and compile a temporary .kwk pack;
  2. concatenate each speaker's WAVs in sorted order into one continuous
     PCM16LE stream (cold state, no per-clip reset) and feed kws_raw_stream;
  3. parse {"keyword_id","time_s","confidence"} detections into
     [frame, keyword_id, confidence] events (frame = (time_s*16000-400)/320,
     20 ms hop, identical to convert_negative57_events.FRAME_SECONDS).

The C runtime applies its own refractory window (default 1200 ms = 60 frames),
which is wider than the downstream 30-frame replay cooldown, so the emitted
events pass through plan/negative57_far_curve.py unchanged.

Usage:
    python3 plan/export_ctc_c_events.py \
        --model model.kwm --tokens keywords/tokens.example.txt \
        --keywords keywords.tsv --manifest neg.jsonl --wav-root <dir> \
        --runtime <build>/kws_raw_stream --out events.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import tempfile
import wave

SCHEMA = "kws-negative57-events-v1"
MODEL_NAME = "ctc_c_runtime"
SAMPLE_RATE = 16000
FRAME_LEN = 400
FRAME_HOP = 320


def read_pcm16(path: pathlib.Path) -> bytes:
    with wave.open(str(path), "rb") as wav:
        if wav.getparams()[:3] != (1, 2, SAMPLE_RATE):
            raise ValueError(f"not 16k mono PCM16: {path}")
        return wav.readframes(wav.getnframes())


def load_manifest(path: pathlib.Path) -> dict[str, list[pathlib.Path]]:
    groups: dict[str, list[pathlib.Path]] = {}
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("expected"):
                raise ValueError(f"negative row {lineno} has non-empty expected")
            spk = row.get("speaker_id")
            rel = row.get("path")
            if not isinstance(spk, str) or not isinstance(rel, str):
                raise ValueError(f"row {lineno} missing speaker_id/path")
            groups.setdefault(spk, []).append(pathlib.Path(rel))
    for spk in groups:
        groups[spk].sort()
    return groups


def tsv_with_threshold(text: str, threshold: float) -> str:
    """Rewrite the threshold column (3rd, 0-based 2) of a keywords TSV."""
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must be in (0, 1)")
    out = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            out.append(line)
            continue
        cols = line.split("\t")
        if len(cols) < 3:
            raise ValueError(f"keywords row has too few columns: {line!r}")
        cols[2] = f"{threshold:.6f}"
        out.append("\t".join(cols))
    return "\n".join(out) + "\n"


def time_to_frame(time_s: float) -> int:
    """C runtime end_sample seconds -> 20 ms feature frame index."""
    return int(round((time_s * SAMPLE_RATE - FRAME_LEN) / FRAME_HOP))


def parse_detections(stdout: str) -> list[list]:
    """Parse kws_raw_stream JSON lines into [[frame, keyword_id, confidence]]."""
    events: list[list] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("type") == "stats":
            continue
        if "keyword_id" not in row or "time_s" not in row:
            raise ValueError(f"unexpected runtime line: {line[:120]}")
        events.append([time_to_frame(float(row["time_s"])),
                       int(row["keyword_id"]), float(row["confidence"])])
    events.sort(key=lambda e: (e[0], e[1]))
    return events


def compile_pack(repo: pathlib.Path, tokens: pathlib.Path,
                 keywords_text: str, threshold: float,
                 out_pack: pathlib.Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tsv = pathlib.Path(tmp) / "keywords.tsv"
        tsv.write_text(tsv_with_threshold(keywords_text, threshold),
                       encoding="utf-8")
        subprocess.run(
            ["python3", str(repo / "tools" / "compile_keywords.py"),
             "--tokens", str(tokens), "--keywords", str(tsv),
             "--out-pack", str(out_pack)],
            check=True, stdout=subprocess.DEVNULL)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--tokens", type=pathlib.Path, required=True)
    parser.add_argument("--keywords", type=pathlib.Path, required=True)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--wav-root", type=pathlib.Path, required=True)
    parser.add_argument("--runtime", type=pathlib.Path, required=True,
                        help="path to built kws_raw_stream")
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)

    repo = pathlib.Path(__file__).resolve().parents[1]
    keywords_text = args.keywords.read_text(encoding="utf-8")
    groups = load_manifest(args.manifest)
    if not groups:
        raise ValueError("manifest has no negative rows")

    with tempfile.TemporaryDirectory() as tmp:
        pack = pathlib.Path(tmp) / "keywords.kwk"
        compile_pack(repo, args.tokens, keywords_text, args.threshold, pack)
        streams = []
        for speaker, rels in groups.items():
            raw = b"".join(read_pcm16(args.wav_root / rel) for rel in rels)
            proc = subprocess.run(
                [str(args.runtime), str(args.model), str(pack), speaker],
                input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                check=True)
            events = parse_detections(proc.stdout.decode("utf-8"))
            streams.append({
                "speaker": speaker,
                "samples": len(raw) // 2,
                "clips": len(rels),
                "events": {MODEL_NAME: events},
            })
            print(speaker, len(rels), len(events), flush=True)

    report = {
        "schema": SCHEMA,
        "models": {
            MODEL_NAME: hashlib.sha256(args.model.read_bytes()).hexdigest(),
        },
        "streams": streams,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        (json.dumps(report, ensure_ascii=False) + "\n").encode("utf-8"))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
