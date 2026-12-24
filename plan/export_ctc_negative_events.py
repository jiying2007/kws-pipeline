#!/usr/bin/env python3
"""Export raw negative-event candidates from a product-CTC (train_ctc) model.

Bridges the retrain trainer (training/train_ctc.py, TinyStreamingRNN token
CTC) to the sealed FAR harness (plan/negative57_far_curve.py).  The gate57
word31.onnx emits 3-class word probabilities; the CTC checkpoint emits
5-token logits, so events are produced by collapsed-CTC suffix matching
(same semantics as research/model_comparison/runner.py GreedyKeywordDecoder)
WITHOUT threshold or cooldown: raw candidates are kept so the downstream
replay applies the single authoritative 30-frame cooldown.

Frame unit: train_ctc frame_hop_samples=320 -> 20 ms, identical to
convert_negative57_events.FRAME_SECONDS=0.02, so frame indices pass through
unchanged.

Usage:
    python3 plan/export_ctc_negative_events.py \
        --checkpoint <model> --manifest <neg.jsonl> \
        --wav-root <dir> --out <events.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import wave

SCHEMA = "kws-negative57-events-v1"
MODEL_NAME = "ctc"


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


def keyword_sequences(checkpoint: dict) -> list[list[int]]:
    """Return [[token ids]] aligned to keyword_id 1..N from the checkpoint."""
    sequences = checkpoint.get("keyword_sequences")
    if not isinstance(sequences, list) or not sequences:
        raise ValueError("checkpoint has no keyword_sequences")
    ids = [int(p.get("keyword_id", i + 1))
           for i, p in enumerate(checkpoint.get("keyword_operating_points") or [])]
    if len(ids) != len(sequences) or ids != list(range(1, len(sequences) + 1)):
        ids = list(range(1, len(sequences) + 1))
    return [list(int(t) for t in seq) for seq in sequences]


def collapse_events(tokens: list[int], confs: list[float],
                    sequences: list[list[int]],
                    max_frames: int = 150) -> list[list]:
    """Raw candidates [[frame, keyword_id, confidence]] from per-frame CTC output.

    Collapsed-CTC suffix matching: keep the most recent non-blank token change
    per frame; when the tail matches a keyword token sequence, emit the
    minimum confidence across the matched tokens.  No threshold and no
    cooldown here (the downstream replay owns de-duplication).
    """
    if len(tokens) != len(confs):
        raise ValueError("tokens and confs must align")
    if max_frames < 1:
        raise ValueError("max_frames must be positive")
    limit = max(len(seq) for seq in sequences)
    history: list[tuple[int, float, int]] = []
    prev = 0
    events: list[list] = []
    for frame, (tok, conf) in enumerate(zip(tokens, confs)):
        if tok != 0 and tok != prev:
            history.append((tok, float(conf), frame))
            history = [h for h in history if frame - h[2] < max_frames][-limit:]
            for wid, seq in enumerate(sequences, start=1):
                tail = history[-len(seq):]
                if [h[0] for h in tail] == list(seq):
                    events.append([frame, wid,
                                   round(min(h[1] for h in tail), 6)])
        prev = tok
    return events


def load_model(checkpoint_path: pathlib.Path, torch):
    """Load the TinyStreamingRNN from a train_ctc checkpoint (CPU, eval)."""
    import sys
    root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "training"))
    from model import TinyStreamingRNN

    checkpoint = torch.load(str(checkpoint_path), map_location="cpu",
                            weights_only=False)
    model = TinyStreamingRNN(int(checkpoint["feature_dim"]),
                             int(checkpoint["hidden_dim"]),
                             int(checkpoint["vocab_size"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def stream_events(raw: bytes, model, checkpoint: dict, torch) -> list[list]:
    """Run one concatenated PCM16 stream through the CTC model."""
    from frontend import features

    if not raw:
        raise ValueError("empty negative stream")
    pcm = torch.frombuffer(bytearray(raw), dtype=torch.int16).float() / 32768.0
    x = features(
        pcm,
        int(checkpoint["feature_dim"]),
        frame_len=int(checkpoint.get("frame_length_samples", 400)),
        hop=int(checkpoint.get("frame_hop_samples", 320)),
        frontend=str(checkpoint.get("frontend_name", "logmel")),
    )
    if x.shape[0] == 0:
        return []
    with torch.no_grad():
        logits = model(x.unsqueeze(0)).squeeze(1)  # (T, vocab)
        probs = logits.softmax(-1)
        confs, tokens = probs.max(-1)
    return collapse_events(tokens.tolist(), confs.tolist(),
                           keyword_sequences(checkpoint))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--wav-root", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)

    import torch
    torch.set_num_threads(1)
    model, checkpoint = load_model(args.checkpoint, torch)
    groups = load_manifest(args.manifest)
    if not groups:
        raise ValueError("manifest has no negative rows")

    streams = []
    for speaker, rels in groups.items():
        raw = b"".join(read_pcm16(args.wav_root / rel) for rel in rels)
        events = stream_events(raw, model, checkpoint, torch)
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
            MODEL_NAME: hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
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
