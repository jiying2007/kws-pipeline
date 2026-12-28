#!/usr/bin/env python3
"""Export per-event scores from an arbitrary speaker-labelled negative WAV set.

Generalizes plan/export_negative57_events.py (hard-wired to HI-MIA holdout) to
any clean negative corpus with speaker-level identity. Output schema is
deliberately identical (kws-negative57-events-v1) so plan/negative57_far_curve.py
consumes it unchanged.

Run on 192.168.1.41 inside the worktree with .venv-kws44:

    export PYTHONPATH=$PWD
    python3 plan/export_negative_events.py \
        --manifest <metadata.jsonl> \
        --wav-root <dir containing manifest paths> \
        --model-root build/iford-gate57 \
        --out <scratch>/negative-events.json

Manifest rows: {"speaker_id": ..., "path": "relative/to/wav-root.wav", ...}
All WAVs must be 16 kHz mono PCM16. The `expected` field, if present, must be
empty (no keyword labels in a negative set).

For each speaker, all clips are concatenated in sorted path order into one
continuous stream (cold engine state, no per-clip reset), matching how the
production FAR evidence is gathered. Per-event confidence is retained on the
model feature-frame index for downstream replay-cooldown scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import wave

SCHEMA = "kws-negative57-events-v1"
FILE = "word31.onnx"
MODEL_SPECS = (
    ("old", None),
    ("joint1212", "joint1212"),
    ("joint2346", "joint2346"),
    ("margin1212", "margin1212"),
    ("margin2346", "margin2346"),
)


def read_pcm16(path: pathlib.Path) -> bytes:
    """Read a WAV and return raw mono 16 kHz PCM16 bytes, or raise."""
    with wave.open(str(path), "rb") as wav:
        if wav.getparams()[:3] != (1, 2, 16000):
            raise ValueError(f"not 16k mono PCM16: {path}")
        return wav.readframes(wav.getnframes())


def load_manifest(path: pathlib.Path) -> dict[str, list[pathlib.Path]]:
    """Group negative WAV paths by speaker; enforce empty `expected`."""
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


def model_paths(model_root: pathlib.Path,
                old_model: pathlib.Path | None = None) -> dict[str, pathlib.Path]:
    """Resolve the 5 frozen models. `old` defaults to the cascade35 baseline
    path used by export_negative57_events.py; override with --old-model."""
    if old_model is None:
        from tools.codex_assets.iford_replay45 import GRAPH
        old_model = GRAPH.with_name(FILE)
    paths: dict[str, pathlib.Path] = {"old": old_model}
    for name, sub in MODEL_SPECS:
        if sub is not None:
            paths[name] = model_root / sub / FILE
    return paths


def stream_events(raw: bytes, sessions: dict) -> dict[str, list]:
    """Run one concatenated PCM16 stream through every model; return events."""
    import torch
    from tools.codex_assets.iford_chain56 import features
    from tools.codex_assets.iford_eval55 import run, candidates

    if not raw:
        raise ValueError("empty negative stream")
    x = features(
        torch.frombuffer(
            bytearray(bytes(160) + raw + bytes(-len(raw) % 1280)),
            dtype=torch.int16,
        ).float() / 32768
    )
    events: dict[str, list] = {}
    for name, net in sessions.items():
        z = run(net, x.numpy())
        events[name] = [
            [i, w, float(p)]
            for i, w, p in candidates(z[:, :3].softmax(1).numpy())
        ]
    return events


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--wav-root", type=pathlib.Path, required=True)
    parser.add_argument("--model-root", type=pathlib.Path, required=True)
    parser.add_argument("--old-model", type=pathlib.Path, default=None,
                        help="path to the old baseline word31.onnx; defaults to cascade35")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    import torch
    from tools.codex_assets.npu_ptq import session

    torch.set_num_threads(1)
    groups = load_manifest(args.manifest)
    if not groups:
        raise ValueError("manifest has no negative rows")

    paths = model_paths(args.model_root, args.old_model)
    sessions = {name: session(path.read_bytes()) for name, path in paths.items()}

    streams = []
    for speaker, rels in groups.items():
        raw = b"".join(read_pcm16(args.wav_root / rel) for rel in rels)
        events = stream_events(raw, sessions)
        streams.append({
            "speaker": speaker,
            "samples": len(raw) // 2,
            "clips": len(rels),
            "events": events,
        })
        print(speaker, len(rels), {k: len(v) for k, v in events.items()}, flush=True)

    report = {
        "schema": SCHEMA,
        "models": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in paths.items()
        },
        "streams": streams,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        (json.dumps(report, ensure_ascii=False) + "\n").encode("utf-8")
    )
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
