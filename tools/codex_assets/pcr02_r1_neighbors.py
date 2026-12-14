"""Isolate neighboring clips at a fixed K2 onset phase. Offline development only."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import pcr02_pending_native as native, pcr02_qivw_pair as pair, pcr02_r1_tail as tail
else:
    import pcr02_pending_native as native
    import pcr02_qivw_pair as pair
    import pcr02_r1_tail as tail


def window(clips, i, phase, left, right):
    if not 0 < i < len(clips)-1 or not 0 <= phase < 480:
        raise ValueError("Need two neighbors and an offset within one 30 ms period")
    origin = sum(len(p)//2 for _, p in clips[:i])
    before, target, after = [p for _, p in clips[i-1:i+2]]
    lead = bytes(2*((origin+phase-len(before)//2) % 480))
    start = (len(lead)+len(before))//2
    pcm = lead + (before if left else bytes(len(before))) + target
    return pcm + (after if right else bytes(len(after))), start, start+len(target)//2


def compare(paths, pcm, regions):
    events = []
    for path in paths:
        proc, _ = native.delivery(path, pcm)
        events.append(tail.parse_delivery(proc, pcm))
    return classify(events, regions)


def classify(events, regions):
    delta = Counter(events[1]) - Counter(events[0])
    removed = Counter(events[0]) - Counter(events[1])
    stats = Counter(trials=1, added=sum(delta.values()), removed=sum(removed.values()))
    changes = []
    for i, label, start, stop in regions:
        # Attribution by first peak dependency only. Keep cross-boundary endings visible.
        rows = [[e for e in group if start <= e[1] < stop] for group in events]
        old, new = [pair.classify(label, [e[0] for e in row]) for row in rows]
        stats["base_"+old] += 1
        stats["candidate_"+new] += 1
        stats["crossing_added"] += sum(delta[e] for e in set(rows[1]) if e[2] > stop)
        if rows[0] != rows[1]:
            changes.append((i, label, old, new))
    return stats, changes


def streams(clips):
    for trial in range(42):
        order = list(range(len(clips)))
        if trial >= 30:
            seed = trial.to_bytes(4, "big")
            order.sort(key=lambda i: sha256(seed+clips[i][1]).digest())
        phase = trial*16 if trial < 30 else 0
        data = bytearray(phase*2)
        regions = []
        for i in order:
            label, pcm = clips[i]
            start = len(data)//2
            data.extend(pcm)
            regions.append((i, label, start, len(data)//2))
        yield "ordered" if trial < 30 else "shuffled", trial, bytes(data), regions


def windows(clips):
    for left, right in ((True, True), (True, False), (False, True), (False, False)):
        for phase in range(480):
            data, start, stop = window(clips, 56, phase, left, right)
            yield f"left{int(left)}_right{int(right)}", phase, data, [(56, 2, start, stop)]


def transfer(clips):
    # Fix the absolute 30 ms clock at the start of the middle clip. Replace
    # one neighbor or the target, never both in the same trial.
    origin = sum(len(p)//2 for _, p in clips[:56])
    for source in range(len(clips)):
        for prev, i, group in ((source, 56, "prefix"), (55, source, "middle")):
            if (group == "prefix" and source == 55) or (group == "middle" and source == 56):
                continue
            label, target = clips[i]
            before = clips[prev][1]
            for ms in (0, 28, 29):
                pad = (origin + ms*16 - len(before)//2) % 480
                start = pad + len(before)//2
                data = bytes(pad*2) + before + target + clips[57][1]
                yield group+str(clips[source][0]), (source, ms), data, [
                    (i, label, start, start+len(target)//2)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "candidate"):
        parser.add_argument("--"+name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--streams", action="store_true")
    mode.add_argument("--transfer", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    paths = args.baseline.resolve(), args.candidate.resolve()
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in paths]
    initial = hashes()
    clips = list(pair.inputs(args.root).values())
    if initial[0] == initial[1] or [y for y, _ in clips[55:58]] != [1, 2, 0]:
        raise ValueError("Need distinct builds and K1/K2/interference controls")
    inputs, expected = ((streams, 42) if args.streams else
                        (transfer, 378) if args.transfer else (windows, 1920))
    digest = sha256()
    totals, changes = defaultdict(Counter), defaultdict(list)
    with ThreadPoolExecutor(4) as pool:
        def run(job):
            group, n, pcm, regions = job
            result = (Counter(trials=1), []) if args.dry_run else compare(paths, pcm, regions)
            return group, n, sha256(pcm).digest(), result
        for group, n, fingerprint, (counts, diff) in pool.map(run, inputs(clips)):
            digest.update(fingerprint)
            totals[group].update(counts)
            if diff:
                changes[group].append((n, diff))
    if initial != hashes() or sum(x["trials"] for x in totals.values()) != expected:
        raise ValueError("Changed build or incomplete replay")
    print(json.dumps(dict(binaries=initial, dry_run=args.dry_run, inputs=digest.hexdigest(),
                          totals=totals, changes=changes), sort_keys=True))


if __name__ == "__main__":
    main()
