"""Paired host replay of raw, extended and leading context for two residual heads."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys

if __package__:
    from . import pcr02_r1_adapt as a
else:
    import pcr02_r1_adapt as a

AUGMENTED = "15d032c966490a3705777cfa3b373d8d01d02fc145a85a5571170cdaaa449c18"


def bounds(proc, ids):
    rows = [tuple(map(int, line.split()[1:])) for line in proc.stderr.splitlines()
            if line.startswith(b"R1_BOUNDS ")]
    if [r[0] for r in rows] != ids:
        raise ValueError("TRACE required")
    for (_, first, last), line in zip(rows, proc.stdout.splitlines()):
        if first < 0 or first > last or 720 + 480 * last != json.loads(line)["end_sample"]:
            raise ValueError("Invalid TRACE bounds")
    return [(w, 720 + 480 * i, 720 + 480 * j) for w, i, j in rows]


def check_prefix(raw, extended, stop):
    if raw != [e for e in extended if e[2] <= stop]:
        raise ValueError("Earlier event depends on future input")


def contexts(clip, other):
    if len(other) < 8000:
        raise ValueError("Short adjacent clip")
    lead = bytes(19200)
    return {"raw": clip, "lead": lead + clip, "tail": clip + bytes(8000),
            "both": lead + clip + bytes(8000), "adjacent": clip + other[:8000]}


def split_rows(buf):
    if len(buf) != 282 * 8:
        raise ValueError("Expected two classifier rows")
    half = len(buf) // 2
    return buf[:half] + bytes(half), bytes(half) + buf[half:]


def isolate(args, clip, weights):
    """Ablate each row in the C decoder. Margins are diagnostic only."""
    _, proc = a.run(args.probe, clip, "--features")
    frames = [list(map(float, line.split()[1:])) for line in proc.stderr.splitlines()
              if line.startswith(b"R1_STUDY ")]
    if len(frames) != (len(clip)//2 - 720)//480 + 1:
        raise ValueError("Unexpected study frames")
    result = {}
    for name, buf in weights.items():
        ablations = split_rows(buf)
        rows = list(struct.iter_unpack("<141d", buf))
        flips = []
        for i, frame in enumerate(frames):
            if len(frame) != 146 or not all(map(math.isfinite, frame)):
                raise ValueError("Invalid study frame")
            old = frame[140:]
            new = old.copy()
            for j, row in enumerate(rows):
                value = row[-1]
                for x, w in zip(frame[:140], row):
                    value += x * w
                new[j + 3] += value
            before, after = (s.index(max(s)) for s in (old, new))
            if before != after:
                flips.append((i, before, after, round(old[before]-old[after], 5),
                              round(new[before]-new[after], 5)))
        result[name] = dict(single=[a.run(args.probe, clip, "--adapt", b)[0] for b in ablations],
                            flips=flips)
    return result


def train_heads(torch, args, model, train):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    classifier = a.classifier(torch, bytearray(model))
    padded, raw = [], []
    for i, _, seq, pcm in train:
        views = a.render(pcm, 76000 + i)
        for view in (pcm, views["room"], views["room_motor"]):
            padded.append((*a.features(torch, classifier, args.probe, a.padded(view)), seq))
        raw.append((*a.features(torch, classifier, args.probe, pcm), seq))
    weights, stats = {}, {}
    weights["aug"], stats["aug"] = a.fit(torch, padded)
    if stats["aug"]["sha256"] != AUGMENTED:
        raise ValueError("Previous residual not reproduced")
    if args.split:
        parts = dict(zip(("xiao", "wo"), split_rows(weights["aug"])))
        return parts, {**stats, **{k: sha256(v).hexdigest() for k, v in parts.items()}}
    weights["anchor"], stats["anchor"] = a.fit(torch, padded + raw, raw)
    return weights, stats


def evaluate(args, weights, cases, scenes):
    negatives = [pcm for w, pcm in cases if not w and len(pcm) >= 8000]
    def replay(pcm, name):
        if name == "base":
            ids, proc = a.run(args.baseline, pcm)
        else:
            ids, proc = a.run(args.probe, pcm, "--adapt", weights[name])
        return bounds(proc, ids)

    def probe(item):
        index, (word, clip) = item
        views = contexts(clip, negatives[index % len(negatives)])
        events = {name: {k: replay(p, name) for k, p in views.items()}
                  for name in ("base", *weights)}
        stop = len(clip) // 2
        for data in events.values():
            for key in ("tail", "adjacent"):
                check_prefix(data["raw"], data[key], stop)
            check_prefix(data["lead"], data["both"], stop + 9600)
        changes = {}
        for name in weights:
            for k in views:
                old, new = ([e[0] for e in events[n][k]] for n in ("base", name))
                changes[f"{name}/{k}/{word}"] = a.compare(word, old, new)
        loss = None
        if any(changes[f"{n}/raw/{word}"]["loss"] for n in weights):
            loss = dict(index=index, word=word, stop=stop, events=events,
                        isolation=isolate(args, clip, weights))
        return changes, loss

    def scene(item):
        (g, w, clip), ms = item
        pcm = a.padded(clip, ms)
        old = [e[0] for e in replay(pcm, "base")]
        return {f"{n}/{g}/{w}": a.compare(w, old, [e[0] for e in replay(pcm, n)])
                for n in weights if n != "aug"}

    counts, losses = defaultdict(Counter), []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for changes, loss in pool.map(probe, enumerate(cases)):
            for key, values in changes.items():
                counts[key].update(values)
            if loss:
                losses.append(loss)
        jobs = ((row, ms) for row in scenes for ms in range(0, 30, args.step))
        for record in pool.map(scene, jobs):
            for key, values in record.items():
                counts[key].update(values)
    return dict(counts=counts, losses=losses, adjacent_sources=len(negatives))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "model", "baseline", "probe"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--step", type=int, choices=(1, 10, 30), default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--split", action="store_true", help="Apply one augmented row at a time")
    args = parser.parse_args()
    model = a.verified(args.model, a.MODEL)
    train, scenes = a.corpus(args.root)
    cases = list(a.inputs(args.root).values())
    if {p for _, _, _, p in train}.intersection(p for _, p in cases):
        raise ValueError("Train PCM leakage")
    def hashes():
        return [sha256(path.read_bytes()).hexdigest() for path in (args.baseline, args.probe)]
    report = dict(binaries=hashes(), model=a.MODEL, cases=len(cases), scenes=len(scenes),
                  train=len(train), step=args.step, dry_run=args.dry_run, split=args.split)
    if not args.dry_run:
        import torch
        if sys.byteorder != "little":
            raise ValueError("Little-endian host required")
        weights, report["fit"] = train_heads(torch, args, model, train)
        report.update(evaluate(args, weights, cases, scenes))
        if hashes() != report["binaries"]:
            raise ValueError("Executable drift")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
