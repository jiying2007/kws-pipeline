"""Diagnostic only. Causal event agreement and additional host stress probes."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"training")]
from tools.codex_assets import npu_pcm, npu_ptq, npu_pair, npu_stress
from tools.codex_assets import npu_r7_review as review, npu_r7_eval as evaluation

BUILD = ROOT/"build"
R7 = BUILD/"npu-r7"
R8 = BUILD/"npu-r8"
MODELS = (BUILD/"npu-r4-noise-1212", R7/"v3-broad1212", R8/"joint-tail24-media")
TRACES = (R7/"base.json", R7/"v3-broad1212.json", R8/"joint-tail24-media.json")


def combine(base, first, second, window=5):
    """One stream. Base has priority, only auxiliary hits require agreement."""
    hits = sorted((frame, path, word) for path, events in enumerate((base, first, second))
                  for frame, word in events)
    emitted = []
    last = {}
    pending = {}
    for frame, path, word in hits:
        if word not in (1, 2) or frame < 0:
            raise ValueError("unknown event")
        if path:
            pending[path, word] = frame
            if frame - pending.get((3-path, word), -window-1) > window:
                continue
            pending.clear()
        if last.get(3-word) == frame or frame - last.get(word, -50) < 50:
            continue
        last[word] = frame
        emitted.append([frame, word])
    return emitted


def fuse(reports):
    base, a, b = reports
    for other in (a, b):
        review.admission(base, other)  # also verifies the paired input order and backend
    rows = [dict(r, events=combine(r["events"], x["events"], y["events"]))
            for r, x, y in zip(*(d["results"] for d in reports))]
    hashes = [d["model"] for d in reports]
    return dict(model=npu_pcm.sha(json.dumps(hashes).encode()), members=hashes,
                bridge=base["bridge"], offline=False, board=False, results=rows,
                scores=evaluation.score(rows), agreement_frames=5, cooldown_frames=50)


def stress():
    import torch
    torch.set_num_threads(1)
    _, cases = evaluation.pair.prepare(BUILD)
    for name, role, label, pcm in cases:
        if role == "development" and name in ("near_clean", "mid_fan", "near_clean_v2", "mid_fan_v2"):
            yield name, label, pcm
    clips = list(npu_pcm.corpus(BUILD/"data-publish/kws-data-20260930"))[:13]
    for draw in range(5):
        for i, (_, label, pcm) in enumerate(clips):
            wave = dict(npu_stress.variants(torch, pcm, 18200+draw*100+i))["white_20dB"]
            audio = (wave*32768).round().clamp(-32768, 32767).to(torch.int16).numpy().tobytes()
            yield "white20", label, audio


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    reports = [json.loads(path.read_bytes()) for path in TRACES]
    bridge = R7/"bridge.so"
    models = []
    for folder, report in zip(MODELS, reports):
        if report["offline"] or report["bridge"] != npu_pcm.sha(bridge.read_bytes()):
            raise ValueError("backend mismatch")
        models.append(npu_pair.bound(folder/"dense/ctc.qdq.onnx", report["model"]))
    baseline = reports[0]
    combined = fuse(reports)
    combined["rejected_by"] = review.admission(baseline, combined)
    combined["changed"] = [i for i, (a, b) in enumerate(zip(baseline["results"], combined["results"]))
                           if a["events"] != b["events"]]
    print("changed", combined["changed"], "reject", combined["rejected_by"], flush=True)
    if args.dry_run:
        return
    client = evaluation.pair.Bridge(bridge)
    runners = [npu_ptq.session(raw) for raw in models]
    extra = []
    for name, label, pcm in stress():
        features = client.features(pcm)
        streams = [client.events(r, features) for r in runners]
        extra.append(dict(name=name, label=label, pcm=npu_pcm.sha(pcm), paths=streams,
                          events=combine(*streams)))
    if len(extra) != 97:
        raise ValueError("invalid stress matrix")
    combined["stress"] = dict(rows=extra, scores=evaluation.score(extra),
                              baseline=evaluation.score([dict(r, events=r["paths"][0]) for r in extra]))
    print(combined["stress"]["baseline"], combined["stress"]["scores"])
    with args.out.open("x") as out:
        json.dump(combined, out, indent=2)


if __name__ == "__main__":
    main()
