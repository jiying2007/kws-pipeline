"""Compare K2 followed by any clip, or K1 and near words after any clip."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_arm_replay import identity
    from .pcr02_r1_recall import groups as clip_groups
    from .pcr02_r1_tail import parse_delivery
else:
    from pcr02_arm_replay import identity
    from pcr02_r1_recall import groups as clip_groups
    from pcr02_r1_tail import parse_delivery


def classify(events, split, stop, label, prefix=2):
    """One event per labelled segment. Allow end lookahead, never early onset."""
    first = second = extra = 0
    for word, start, end, _ in events:
        if prefix and word == prefix and not first and 0 < start <= split and end <= split + 4800:
            first = 1
        elif label and word == label and not second and split < start <= stop and end <= stop + 4800:
            second = 1
        else:
            extra += 1
    return first, second, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "candidate"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--k1-after-all", action="store_true",
                        help="Use every prefix before K1 positives and near-word negatives")
    args = parser.parse_args()
    programs = [args.baseline.resolve(), args.candidate.resolve()]

    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in programs]

    initial = hashes()
    if initial[0] == initial[1]:
        parser.error("Expected distinct programs")
    source = [(name, clip) for name, cases in clip_groups(args.root) for clip in cases]
    clips = [clip for _, clip in source]
    if Counter(k for k, _ in clips) != {0: 60, 1: 35, 2: 35}:
        raise ValueError("Unexpected development labels")
    if args.k1_after_all:
        suffixes = [j for j, (name, (k, _)) in enumerate(source) if k == 1 or name == "near-words"]
        if Counter(clips[j][0] for j in suffixes) != {0: 6, 1: 35}:
            raise ValueError("Unexpected near-word labels")
        jobs = [(i, j) for i in range(len(clips)) for j in suffixes]
    else:
        jobs = [(i, j) for i, (k, _) in enumerate(clips) if k == 2 for j in range(len(clips))]
    groups = [Counter() for _ in range(3)]
    report = dict(binaries=initial, inference=not args.dry_run, groups=groups, k1_after_all=args.k1_after_all,
                  clips=[(k, sha256(p).hexdigest()) for k, p in clips], changes=[])

    def probe(pair):
        i, j = pair
        label, tail = clips[j]
        head = clips[i][1]
        pcm = head + tail + bytes(280 * 32)
        results = [subprocess.run([exe, "--delivery"], input=pcm, capture_output=True,
                                  timeout=90, check=True) for exe in programs]
        if identity(results[0]) != identity(results[1]):
            raise ValueError("Model or pack mismatch")
        rows = [parse_delivery(result, pcm) for result in results]
        stats = [classify(row, len(head)//2, (len(head)+len(tail))//2, label, clips[i][0])
                 for row in rows]
        return rows, stats, identity(results[0])

    if args.dry_run:
        for _, j in jobs:
            groups[clips[j][0]]["trials"] += 1
    else:
        with ThreadPoolExecutor(3) as pool:
            for (i, j), (rows, stats, ids) in zip(jobs, pool.map(probe, jobs)):
                if report.setdefault("identity", ids) != ids:
                    raise ValueError("Model or pack changed")
                group = groups[clips[j][0]]
                group["trials"] += 1
                for key, (first, second, extra) in zip(("baseline", "candidate"), stats):
                    group.update({key + "_first": first, key + "_second": second,
                                  key + "_both": first * second, key + "_extra": extra})
                for key, a, b in zip(("first", "second", "extra"), *stats):
                    group[key + "_added"] += max(b-a, 0)
                    group[key + "_lost"] += max(a-b, 0)
                if rows[0] != rows[1]:
                    report["changes"].append([i, j, rows])
        if not all(g["baseline_first"] and g["candidate_first"] for g in groups if g):
            raise ValueError("Missing positive controls")
    if hashes() != initial:
        raise ValueError("Changed binary")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
