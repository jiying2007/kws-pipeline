#!/usr/bin/env python3
"""Export per-event scores from the independent HI-MIA holdout negative set.

Run on 192.168.1.41 inside the kws-pipeline-plan worktree with .venv-kws44:

    export PYTHONPATH=$PWD
    python3 plan/export_negative57_events.py \
        --root build/iford-gate57 \
        --out <scratch>/negative57-events.json

Loads the same 15 holdout streams and 5 models as iford_negative57.py, but
keeps each candidate's confidence instead of only replay counts. Output:

    {"schema": "kws-negative57-events-v1", "models": {...},
     "streams": [{"speaker": ..., "samples": ..., "events": {model: [[i,w,p],...]}}]}

The events are on the model feature frame index; use eval/iteration_report.py
after mapping to the harness detection schema.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np
import torch

from tools.codex_assets.iford_chain56 import BUILD, features, r
from tools.codex_assets.iford_eval55 import run, candidates
from tools.codex_assets.pcr02_r1_stress import load, verify

SCHEMA = "kws-negative57-events-v1"
SPLIT = BUILD / "himia-hardneg-20260928/speaker-split.json"
SPLIT_SHA = "d9577a42b98748fb0691585117abfdf3722acaf07dd2db489abf092796d758b1"
FILE = "word31.onnx"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    verify(SPLIT, SPLIT_SHA)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    groups, pcm = load(BUILD / "himia-hardneg-20260928")
    if not groups or set(groups) != set(split["holdout_speakers"]):
        raise ValueError("holdout speaker set mismatch")

    paths = {"old": r.GRAPH.with_name(FILE)}
    for mode in ("joint", "margin"):
        for seed in (1212, 2346):
            paths[mode + str(seed)] = args.root / (mode + str(seed)) / FILE
    sessions = {k: r.old.npu_ptq.session(f.read_bytes())
                for k, f in paths.items()}

    streams = []
    for speaker, keys in groups.items():
        raw = b"".join(pcm[k] for k in keys)
        x = features(torch.frombuffer(
            bytearray(bytes(160) + raw + bytes(-len(raw) % 1280)),
            dtype=torch.int16).float() / 32768)
        events = {}
        for name, net in sessions.items():
            z = run(net, x.numpy())
            events[name] = [[i, w, float(p)]
                            for i, w, p in candidates(z[:, :3].softmax(1).numpy())]
        streams.append({"speaker": speaker, "samples": len(raw) // 2,
                        "clips": len(keys), "events": events})
        print(speaker, {k: len(v) for k, v in events.items()}, flush=True)

    report = {
        "schema": SCHEMA,
        "models": {k: hashlib.sha256(f.read_bytes()).hexdigest()
                   for k, f in paths.items()},
        "streams": streams,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
