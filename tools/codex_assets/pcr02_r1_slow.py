"""Matched K2 tempo and cross-recording joins. Only live feed callbacks count."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path

if __package__:
    from .pcr02_r1_cooldown import feed, human
    from .pcr02_r1_tempo import RATES, transform, development_clips
else:
    from pcr02_r1_cooldown import feed, human
    from pcr02_r1_tempo import RATES, transform, development_clips


def sources(root):
    probes = [row for row in development_clips(root) if row[0]]
    verdicts = {pcm: v for _, _, word, pcm, v in human.reviewed(root) if word == 2}
    subset = [(i, pcm, verdicts[pcm]) for i, (word, pcm) in enumerate(probes) if word == 2]
    if len(probes) != 70 or Counter(row[2] for row in subset) != {"accepted": 27, "rejected": 8}:
        raise ValueError("Unexpected K2 probe coverage")
    return subset


def joins(subset, ffmpeg=None):
    halves = {}
    for i, pcm, verdict in subset:
        if verdict != "accepted":
            continue
        if ffmpeg is not None:
            pcm = transform(pcm, 80, ffmpeg)
        start, end = human.edges(pcm)
        cut = start + human.quiet_cut(pcm[start:end])
        halves[i] = pcm[:cut], pcm[cut:]
    for i, (left, _) in halves.items():
        for j, (_, right) in halves.items():
            if i == j:
                continue
            for gap in (0, 300, 600):
                yield (i, j, gap), left + bytes(32 * gap) + right + bytes(16000)


def tempo(subset, ffmpeg):
    for i, pcm, verdict in subset:
        for rate in RATES:
            audio = transform(pcm, rate, ffmpeg)
            for offset in range(0, 30, 1 if i == 43 else 10):
                yield (i, rate, offset), bytes(32 * offset) + audio + bytes(16000)


def compare(before, after):
    if before == after:
        if not before:
            return "quiet"
        return "same_k2" if [w for w, _ in before] == [2] else "same_other"
    if not before and [w for w, _ in after] == [2]:
        return "added_k2"
    return "other_change"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "candidate"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--joins", action="store_true")
    mode.add_argument("--slow-joins", action="store_true", help="Join after slowing each accepted source to 80%")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.joins and not args.ffmpeg:
        parser.error("--ffmpeg required for tempo controls")
    paths = [args.baseline.resolve(), args.candidate.resolve()]
    if not args.joins:
        paths.append(args.ffmpeg.resolve())

    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in paths]

    initial = hashes()
    if initial[0] == initial[1]:
        parser.error("Expected distinct programs")
    subset = sources(args.root)
    labels = {i: v for i, _, v in subset}
    if args.slow_joins:
        jobs = joins(subset, paths[2])
    else:
        jobs = joins(subset) if args.joins else tempo(subset, paths[2])
    totals, groups, changes = Counter(), {}, []
    digest = sha256()

    def run(job):
        key, pcm = job
        results = [] if args.dry_run else [
            feed.observe([exe], "--live-delivery", "block", pcm)[1] for exe in paths[:2]]
        return key, sha256(pcm).digest(), results

    with ThreadPoolExecutor(4) as pool:
        while block := list(islice(jobs, 48)):
            for key, fingerprint, results in pool.map(run, block):
                digest.update(fingerprint)
                i, second, third = key
                if args.slow_joins or args.joins:
                    group = f"{'slow_join' if args.slow_joins else 'join'}/{third}"
                else:
                    group = f"{'focus' if i == 43 else labels[i]}/{second}"
                status = compare(*results) if results else "dry"
                groups.setdefault(group, Counter())[status] += 1
                totals[status] += 1
                if results and results[0] != results[1]:
                    changes.append([key, *results])
    if initial != hashes():
        raise ValueError("Binary changed during audit")
    print(json.dumps(dict(binaries=initial, pcm=digest.hexdigest(), totals=totals,
                          groups=groups, changes=changes), sort_keys=True))


if __name__ == "__main__":
    main()
