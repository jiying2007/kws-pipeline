"""Recreate training timelines and separate the teacher's first two syllables."""
import argparse
import json
from pathlib import Path
import numpy as np

from tools.codex_assets import iford_prefix48 as previous, iford_six as s
from tools.codex_assets.iford_temporal45 import inc, views, torch


def waves():
    groups, _ = s.pair.corpus(inc.ROOT / "build/data-publish/kws-data-20260930")
    rows, _, _ = s.r7.enrich(groups, *s.r7.scenes.load(inc.ROOT / "build"), "broad")
    rows.extend(s.v.rows(groups, True))
    s.weak_repeats(torch, rows)
    return [(np.frombuffer(pcm, "<i2").astype(np.float32), k, s.pair.sha(pcm))
            for _, _, pcm, k, _ in rows]


def prefix_length(path, delay, speed, block):
    """Return valid prefix chunks in a six-block history, zero if no boundary fits."""
    if len(path) != 4 or not all(a < b for a, b in zip(path, path[1:])) or speed <= 0:
        raise ValueError("invalid teacher peaks")
    second, third = [p * 320 / speed + delay for p in path[1:3]]
    # A block has ten 30ms frames. Only retain chunks with their last
    # frame between the second and third peaks, not a guessed fixed mask.
    cut = int((third - 1 - 4320) // 4800)
    if cut * 4800 + 4320 < second or not 0 <= cut < block or block - cut > 5:
        return 0
    return 6 - (block - cut)


def align(x, y, rows, info, name):
    rng = np.random.default_rng(45)
    table = {a["pcm"]: a for a in info["alignment"]}
    starts = torch.where(x[:, -2].abs().sum(1) == 0)[0].tolist() + [len(x)]
    negative = [wave for wave, k, _ in rows if not k]
    length = torch.zeros(len(y), dtype=torch.long)
    index = 0
    for wave, k, digest in rows:
        prev = negative[rng.integers(len(negative))]
        record = table.get(digest, dict(path=[], end=0, label=0))
        if k != record["label"]:
            raise ValueError("training label mismatch")
        for j, (pcm, delay, speed, stop) in enumerate(views(
                wave, k, record["end"] * 320, record["path"], rng, prev,
                align_prefix=True, weak=name == "weak")):
            if name == "s02" and j >= 2:
                continue
            lo, hi = starts[index:index+2]
            index += 1
            chunks = (len(pcm)//2 - 240) // 4800
            if hi - lo != chunks:
                raise ValueError(("timing drift", name, index, hi-lo, chunks))
            if k:
                for b in range(chunks):
                    expected = -640 <= 4800*b + 5040 - stop < 7300
                    if bool(y[lo+b] == k) != expected:
                        raise ValueError("positive endpoint drift")
                    if expected:
                        length[lo+b] = prefix_length(record["path"], delay, speed, b)
    if index != len(starts)-1:
        raise ValueError("incomplete timeline")
    return length


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--negative-package", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = waves()
    meta = json.loads((inc.ROOT / "build/iford-teacher32/targets/teachers.json").read_text())
    if [r[-1] for r in rows] != meta["pcm"]:
        raise ValueError("training split drift")
    root = inc.ROOT / "build/iford-gate46"
    lengths = []
    for name in ("large", "weak", "s02"):
        x, y, *_ = torch.load(root / (name+".pt"), weights_only=True, map_location="cpu")
        lengths.append(align(x, y, rows, meta, name))
    length = torch.cat(lengths)
    data, hashes = previous.load_views(root)
    tag = "aligned"
    if args.negative_package:
        from tools.codex_assets.iford_negatives49 import append
        data = append(data, args.negative_package)
        length = torch.nn.functional.pad(length, (0, len(data[1])-len(length)))
        hashes["confusable119"] = previous.tp.sha256(
            (inc.ROOT / "build/himia-hardneg-20260928/real-hardneg-accepted.jsonl").read_bytes()
        ).hexdigest()
        tag = "expanded"
    print("aligned", torch.bincount(data[1][length>0]).tolist(), "of",
          torch.bincount(data[1][data[1]>0]).tolist(), flush=True)
    if args.dry_run:
        return
    for seed in (45, 2346, 3407):
        weights = previous.train(data, seed, True, prefix_lengths=length)
        with (args.root / f"{tag}-{seed}.json").open("x") as f:
            json.dump(dict(weights=weights, seed=seed, teacher=previous.tp.PIN,
                           inputs=hashes, encoder=previous.DIGEST), f, allow_nan=False)
        print(seed, flush=True)


if __name__ == "__main__":
    main()
