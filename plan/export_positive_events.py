#!/usr/bin/env python3
"""Export paired positive FRR curves on the SAME gate57 checkpoints as the
negative FAR events, removing the documented caveat in
plan/joint-frr-far-result-20261220.md (positive curve came from gate56).

For each frozen S02 suite slot, reconstruct the exact PCM (sha256-anchored to
baseline-56-conf/references.jsonl), run it through the five gate57 word31
checkpoints with a cold engine state, and keep two-frame candidates with
per-event confidence. The output schema mirrors kws-negative57-events-v1 but
carries expected keyword labels, so the same replay cooldown and time axis
(frame * 0.02s) apply on both sides of the joint analysis.

Run on 192.168.1.41 inside the worktree with .venv-kws44:

    export PYTHONPATH=$PWD
    python3 plan/export_positive_events.py \
        --model-root build/iford-gate57 \
        --reference-dir build/baseline-56-conf \
        --suites repeat clean mixed overlap background \
        --out <scratch>/positive-events.json

Positive slots are kept per suite; speech/transfer are opt-in because their
rebuild spawns a slow worker. Speaker/room identity is not reused across the
negative side (the two corpora are disjoint by construction).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

SCHEMA = "kws-positive-events-v1"
FRAME_SECONDS = 0.02
MODEL_SPECS = (
    ("old", None),
    ("joint1212", "joint1212"),
    ("joint2346", "joint2346"),
    ("margin1212", "margin1212"),
    ("margin2346", "margin2346"),
)


def load_references(path: pathlib.Path) -> dict[str, dict]:
    """Map pcm_sha256 -> reference row (duration, expected keyword).

    Used only as an identity cross-check when a matching reference exists;
    the authoritative slot labels come from the S02 suite spans themselves.
    """
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sha = row.get("pcm_sha256")
        if sha:
            out[sha] = row
    return out


def recover_pcm(raw: bytes, start: int, span_end: int, sha: str,
                block: int, tail: int) -> bytes | None:
    """Recover exact PCM bytes using the span's sha256 anchor.

    pack() appends a partial-block pad plus TAIL blocks, so the PCM length is
    not always a multiple of BLOCK. Scan the last partial block (<= BLOCK
    candidates) and pick the prefix whose digest equals the span SHA.
    """
    upper = span_end - tail  # in BLOCK units; PCM ends at or before this
    base = start * block
    hi = upper * block
    for end in range(hi, hi - block - 1, -1):
        if end <= base:
            break
        candidate = raw[base:end]
        if hashlib.sha256(candidate).hexdigest() == sha:
            return candidate
    return None


def model_paths(model_root: pathlib.Path, old_model: pathlib.Path) -> dict[str, pathlib.Path]:
    paths = {"old": old_model}
    for name, sub in MODEL_SPECS:
        if sub is not None:
            paths[name] = model_root / sub / "word31.onnx"
    return paths


def stream_candidates(raw: bytes, sessions: dict) -> dict[str, list]:
    """Run a single cold-start clip through every model, return candidates."""
    import torch
    from tools.codex_assets.iford_chain56 import features
    from tools.codex_assets.iford_eval55 import run, candidates

    if not raw:
        raise ValueError("empty positive clip")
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
    parser.add_argument("--model-root", type=pathlib.Path, required=True)
    parser.add_argument("--old-model", type=pathlib.Path, default=None)
    parser.add_argument("--reference-dir", type=pathlib.Path, required=True)
    parser.add_argument("--suites", nargs="+", default=[
        "repeat", "mixed", "speech", "transfer"],
        help="S02 suites whose baseline JSON is present in iford-audit29; "
             "clean/overlap/background are not rebuildable via fetch()")
    parser.add_argument("--max-per-suite", type=int, default=0,
                        help="debug cap on positive slots per suite")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    import torch
    from tools.codex_assets.npu_ptq import session
    from tools.codex_assets.iford_continuous import BLOCK, TAIL
    from tools.codex_assets.iford_s02_56 import fetch

    torch.set_num_threads(1)
    if args.old_model is None:
        from tools.codex_assets.iford_replay45 import GRAPH
        args.old_model = GRAPH.with_name("word31.onnx")
    paths = model_paths(args.model_root, args.old_model)
    sessions = {name: session(path.read_bytes()) for name, path in paths.items()}

    refs = load_references(args.reference_dir / "references.jsonl")
    suites = []
    matched_total = 0
    for suite in args.suites:
        slots = []
        streams = list(fetch(suite))
        for name, raw, spans, _names in streams:
            for idx, (a, b, label, sha) in enumerate(spans):
                if label <= 0:
                    continue
                pcm = recover_pcm(raw, a, b, sha, BLOCK, TAIL)
                if pcm is None:
                    continue
                events = stream_candidates(pcm, sessions)
                duration_s = round(len(pcm) / 2 / 16000, 6)
                ref = refs.get(sha)
                slots.append({
                    "recording": f"{suite}-{name}-{idx:04d}",
                    "scenario": suite,
                    "pcm_sha256": sha,
                    "duration_s": duration_s,
                    "expected": [{"keyword_id": int(label),
                                  "start_s": 0.0, "end_s": duration_s}],
                    "baseline_recording": ref.get("recording") if ref else None,
                    "events": events,
                })
                matched_total += 1
                if args.max_per_suite and len(slots) >= args.max_per_suite:
                    break
            if args.max_per_suite and len(slots) >= args.max_per_suite:
                break
        if slots:
            suites.append({"suite": suite, "slots": slots})
        print(suite, "slots", len(slots), flush=True)

    report = {
        "schema": SCHEMA,
        "models": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in paths.items()
        },
        "frame_seconds": FRAME_SECONDS,
        "replay_cooldown_frames": 30,
        "replay_semantics": "gate57-replay-v1",
        "matched_slots": matched_total,
        "suites": suites,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        (json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    )
    print("wrote", args.out, "matched", matched_total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
