"""Audit first-peak attribution with fixed-clock, equal-length PCM ablations."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_neighbors as neighbors
    from .pcr02_r1_rhythm import quiet_cut
else:
    import pcr02_r1_neighbors as neighbors
    from pcr02_r1_rhythm import quiet_cut


def probes(pcm, start, seam, stop):
    if not 0 <= start < seam < stop <= len(pcm)//2 or len(pcm) % 2:
        raise ValueError("Invalid adjoining intervals")
    # Keep 30 ms frame and 40 ms delivery clocks aligned. Include context on both sides.
    origin = max(0, start - 32000)//1920*1920
    left = pcm[2*start:2*seam]
    right = pcm[2*seam:2*stop]
    before = pcm[2*origin:2*start]
    after = pcm[2*stop:2*(stop+16000)]
    parts = before, left, right, after
    for name, mask in (("original", "1111"), ("mute_left", "1011"),
                       ("mute_right", "1101"), ("left_only", "0100"),
                       ("right_only", "0010"), ("mute_both", "1001")):
        yield name, origin, b"".join(p if keep == "1" else bytes(len(p))
                                    for p, keep in zip(parts, mask))
    cut = quiet_cut(right)
    suffix = bytes(len(right)-cut+len(after))
    yield "cut", origin, before+left+right[:cut]+suffix
    yield "cut_only", origin, bytes(len(before)+len(left))+right[:cut]+suffix
    yield "pair", origin, bytes(len(before))+left+right+bytes(len(after))
    for ms in (120, 240, 480, 960):
        yield f"gap{ms}", origin, before+left+bytes(32*ms)+right+after


def inspect_stream(path, job):
    _, trial, pcm, regions = job
    events = neighbors.tail.decode(path, pcm)
    rows = []
    for j, (index, label, start, seam) in enumerate(regions):
        if label:
            continue
        for event in events:
            word, first, end, delivery = event
            if not start <= first < seam:
                continue
            if j+1 == len(regions):
                raise ValueError("No following clip for ablation")
            right, target, boundary, stop = regions[j+1]
            if boundary != seam:
                raise ValueError("Nonadjacent clips")
            row = dict(trial=trial, left=index, right=right, target=target, word=word,
                       cut=quiet_cut(pcm[2*seam:2*stop])//2, right_samples=stop-seam,
                       offset=[first-seam, end-seam, delivery-seam],
                       crosses=end > seam, same_next=word == target,
                       next_events=[w for w, b, _, _ in events if seam <= b < stop])
            variants = {}
            for name, origin, clip in probes(pcm, start, seam, stop):
                replay = neighbors.tail.decode(path, clip)
                absolute = [(w, b+origin, e+origin, d+origin) for w,b,e,d in replay]
                if name == "original" and event not in absolute:
                    raise ValueError("Window failed to reproduce the full event")
                # Keep every local event. Match by terminal dependency, never callback time.
                variants[name] = [(w,b-seam,e-seam,d-seam) for w,b,e,d in absolute]
            row["variants"] = variants
            rows.append(row)
    return rows


def summarize(rows):
    stats = Counter()
    for row in rows:
        stats["events"] += 1
        stats["crosses"] += row["crosses"]
        stats["same_next"] += row["same_next"]
        stats["next_has_event"] += bool(row["next_events"])
        for name, events in row["variants"].items():
            gap = int(name[3:])*16 if name.startswith("gap") else 0
            stats[name+"_same_bounds"] += (row["word"], *row["offset"]) in map(tuple, events)
            stats[name+"_bridge"] += any(w == row["word"] and b < 0 and gap < e <= gap+row["right_samples"]
                                         for w, b, e, _ in events)
            stats[name+"_delivered_before_right"] += any(w == row["word"] and 0 < d <= gap
                                                         for w, _, _, d in events)
            stats[name+"_right_hit"] += [w for w,b,_,_ in events
                                         if gap <= b < gap+row["right_samples"]] == [row["target"]]
            distances = [abs(end-row["offset"][1]) for w, _, end, _ in events if w == row["word"]]
            stats[name+"_exact_end"] += distances.count(0) == 1
            stats[name+"_within120"] += sum(d <= 1920 for d in distances) == 1
    return stats


def pairs(clips, phase):
    for i, (label, left) in enumerate(clips):
        if label:
            continue
        for j, (target, right) in enumerate(clips):
            if target != 2:
                continue
            pad = (-len(left)//2) % 480 + phase*16
            seam = pad + len(left)//2
            cut = quiet_cut(right)
            for gap in (0, 120, 240, 480):
                start = seam + gap*16
                head = bytes(2*pad)+left+bytes(32*gap)
                for name, data in (("full", right), ("cut", right[:cut]+bytes(len(right)-cut))):
                    yield i, j, gap, name, head+data+bytes(16000), seam, start


def classify(events, seam, start):
    bridge = [w for w,b,e,_ in events if b < seam and e > start]
    return Counter(trials=1, events=len(events), crossing=int(2 in bridge),
                   single_k2=int([w for w,_,_,_ in events] == [2]),
                   right_k2=int([w for w,b,_,_ in events if b >= start] == [2]),
                   before_right=int(any(d <= start for _,_,_,d in events)),
                   multiple=int(len(events) > 1), k1=int(any(w == 1 for w,_,_,_ in events)))


def sweep(path, clips, phase, dry_run):
    def run(job):
        i, j, gap, name, pcm, seam, start = job
        events = [] if dry_run else neighbors.tail.decode(path, pcm)
        return i, j, gap, name, sha256(pcm).digest(), events, seam, start

    def batches(pool):
        jobs = pairs(clips, phase)
        while batch := list(islice(jobs, 64)):
            yield from pool.map(run, batch)

    digest, totals, crossings = sha256(), {}, {}
    with ThreadPoolExecutor(4) as pool:
        for i, j, gap, name, fingerprint, events, seam, start in batches(pool):
            digest.update(fingerprint)
            key = name+str(gap)
            counts = Counter(trials=1) if dry_run else classify(events, seam, start)
            totals.setdefault(key, Counter()).update(counts)
            if counts["crossing"]:
                crossings.setdefault(key, []).append((i, j))
    if len(totals) != 8 or any(v["trials"] != 494 for v in totals.values()):
        raise ValueError("Incomplete Cartesian product")
    return dict(inputs=digest.hexdigest(), phase_ms=phase, totals=totals, crossings=crossings)


def source_texts(root):
    # Join by file hash for Qwen20, where the split manifest only names the
    # recording. Intended text is not a verified transcript of the joined PCM.
    review = root / "qwen-tts-20260928/qwen3-stage2-asr-review.jsonl"
    texts = {}
    for line in review.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if texts.setdefault(row["file_sha256"], row["intended_text"]) != row["intended_text"]:
            raise ValueError("Conflicting source text")
    labels = {}

    def read(directory, filename, row):
        pcm = neighbors.pair.read_clip(directory, filename, row)
        labels[sha256(pcm).hexdigest()] = row.get("text") or texts[row["file_sha256"]]
        return pcm

    cases = neighbors.pair.inputs(root, read)
    names = [labels[key] for key in cases]
    if Counter(name for name, (y, _) in zip(names, cases.values()) if not y) != {
            "你好你好": 7, "窝小窝": 19}:
        raise ValueError("Unexpected negative sources")
    return names


def controls(clips, names, phase):
    for i, (label, pcm) in enumerate(clips):
        if label == 0:
            lead = (-len(pcm)//2) % 480 + phase*16
            yield "left", bytes(2*lead)+pcm+bytes(16000)
        if label == 2:
            cut = quiet_cut(pcm)
            yield "right", bytes(phase*32)+pcm+bytes(16000)
            yield "cut_only", bytes(phase*32)+pcm[:cut]+bytes(len(pcm)-cut+16000)
    for i, _, gap, name, data, _, _ in pairs(clips, phase):
        if gap == 0 and name == "cut":
            yield names[i], data


def control_report(path, clips, names, dry_run):
    def run(job):
        name, pcm = job
        words = [] if dry_run else [w for w, _, _, _ in neighbors.tail.decode(path, pcm)]
        outcome = "planned" if dry_run else {(): "none", (1,): "K1", (2,): "K2"}.get(tuple(words), "multiple")
        return name, outcome, sha256(pcm).digest()

    digest, totals = sha256(), {}
    with ThreadPoolExecutor(4) as pool:
        for phase in (0, 10, 20):
            stats = {}
            for name, outcome, fingerprint in pool.map(run, controls(clips, names, phase)):
                digest.update(fingerprint)
                stats.setdefault(name, Counter())[outcome] += 1
            if {k: sum(v.values()) for k, v in stats.items()} != {
                    "left": 26, "right": 19, "cut_only": 19, "窝小窝": 361, "你好你好": 133}:
                raise ValueError("Incomplete controls")
            totals[phase] = stats
    return dict(inputs=digest.hexdigest(), totals=totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--controls", action="store_true", help="Compare isolated and joined source texts")
    mode.add_argument("--pair-phase", type=int, choices=(0, 10, 20),
                        help="Sweep all 26 x 19 negative/K2 pairs at the selected onset phase in ms")
    args = parser.parse_args()
    path = args.replay.resolve(strict=True)
    digest = sha256(path.read_bytes()).hexdigest()
    clips = list(neighbors.pair.inputs(args.root).values())
    jobs = [job for job in neighbors.streams(clips) if job[0] == "shuffled"]
    if len(jobs) != 12 or sum(not y for job in jobs for _, y, _, _ in job[3]) != 312:
        raise ValueError("Incomplete shuffled inputs")
    result = dict(replay=digest, dry_run=args.dry_run, streams=len(jobs), negatives=312,
                  inputs=sha256(b"".join(sha256(job[2]).digest() for job in jobs)).hexdigest())
    if args.controls:
        result = dict(replay=digest, dry_run=args.dry_run,
                      **control_report(path, clips, source_texts(args.root), args.dry_run))
    elif args.pair_phase is not None:
        result = dict(replay=digest, dry_run=args.dry_run,
                      **sweep(path, clips, args.pair_phase, args.dry_run))
    elif not args.dry_run:
        with ThreadPoolExecutor(4) as pool:
            groups = pool.map(lambda job: inspect_stream(path, job), jobs)
            rows = [row for group in groups for row in group]
        result.update(rows=rows, totals=summarize(rows),
                      triggered_windows=len({(r["trial"], r["left"]) for r in rows}))
    if digest != sha256(path.read_bytes()).hexdigest():
        raise ValueError("Replay changed during audit")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
