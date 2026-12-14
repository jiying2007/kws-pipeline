"""Paired development-only recall diagnostics. Padding is never applied to live audio."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

if __package__:
    from .pcr02_qivw_pair import classify, inputs, replay
    from .pcr02_r1_stream import read_clip
else:
    from pcr02_qivw_pair import classify, inputs, replay
    from pcr02_r1_stream import read_clip


def groups(root, reader=read_clip):
    original = inputs(root, reader)
    seen = set(original)
    yield "development64", list(original.values())
    archive = root / "software-closure-20260928"
    specs = [
        ("train", archive / "qwen3-train/manifest.jsonl", ".", 24),
        ("scene-derived", archive / "scene-train/manifest.jsonl", "audio", 24),
        ("near-words", archive / "qwen-competitor-pilot/manifest.jsonl", ".", 6),
        ("voxcpm", root / "voxcpm2-20260928/voxcpm2-probe-manifest.jsonl", "probe", 6),
        ("cosy", root / "cosyvoice-sft-20260928/cosy-sft-probe-manifest.jsonl", "samples", 6),
    ]
    for group, path, directory, count in specs:
        cases = []
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            label = {"你好小窝": 1, "小窝小窝": 2, "窝小窝": 0, "你好你好": 0,
                     "你好亚": 0, "你好小吴": 0}[row["text"]]
            if label != (row["keyword_id"] or 0):
                raise ValueError("Unexpected label")
            pcm = reader(path.parent / directory, Path(row["audio_path"]).name, row)
            key = hashlib.sha256(pcm).hexdigest()
            if key in seen:
                raise ValueError("Duplicate PCM across development sets")
            seen.add(key)
            cases.append((label, pcm))
        if len(cases) != count:
            raise ValueError("Incomplete development set")
        yield group, cases


def evaluate(job):
    name, cases, lead, tail, baseline, candidate = job
    before, after = Counter(), Counter()
    losses = gains = 0
    for label, data in cases:
        pcm = bytes(lead * 32) + data + bytes(tail * 32)
        old = classify(label, replay(baseline, pcm))
        new = classify(label, replay(candidate, pcm))
        before[old] += 1
        after[new] += 1
        correct = "hit" if label else "negative_clear"
        losses += int(old == correct and new != correct)
        gains += int(old != correct and new == correct)
    return dict(group=name, lead_ms=lead, tail_ms=tail, baseline=before, candidate=after,
                lost=losses, gained=gains)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "candidate"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    sets = list(groups(args.root))
    identities = [hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (args.baseline, args.candidate)]
    if identities[0] == identities[1]:
        parser.error("Expected distinct executables")
    print(json.dumps(dict(clips=sum(len(c) for _, c in sets), executables=identities)))
    if args.dry_run:
        return
    jobs = [(name, cases, lead, tail, args.baseline, args.candidate)
            for name, cases in sets for lead, tail in ((0, 0), (0, 250), (250, 250))]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(evaluate, jobs):
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
