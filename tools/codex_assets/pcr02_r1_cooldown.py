"""Audit K1 delivery while K2 is refractory. No EOF flush or vendor calls."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_feed_only as feed, pcr02_r1_human_join as human
else:
    import pcr02_r1_feed_only as feed
    import pcr02_r1_human_join as human


def jobs(clips, edited, negatives=None):
    for i, (word, left) in enumerate(clips):
        if word != 2:
            continue
        for j, (label, right) in enumerate(clips if negatives is None else negatives):
            if label != (1 if negatives is None else 0):
                continue
            if edited:
                begin, end = human.edges(right)
                cut = begin+human.quiet_cut(right[begin:end])
                for gap in (120, 180, 240, 300):
                    yield (i, j, gap), left+right[begin:cut]+bytes(32*gap)+right[cut:]+bytes(16000)
            else:
                for phase in (0, 10, 20):
                    yield (i, j, phase), bytes(32*phase)+left+right+bytes(16000)


def compare(before, after):
    if before[0] != after[0] or before[2] != after[2]:
        raise ValueError("Event identity or acoustic bounds changed")
    if len(before[1]) != len(after[1]) or len(before[1]) != len(before[2]):
        raise ValueError("Expected complete host TRACE")
    changes = []
    previous = None
    for (word, old), (other, new), line in zip(before[1], after[1], before[2]):
        token, first, last = map(int, line.split()[1:])
        if token != word or word != other or first > last or new > old:
            raise ValueError("Invalid event or late delivery")
        if new < old:
            if word != 1 or previous is None or not 0 < last-previous < 36:
                raise ValueError("Early delivery outside K2 cooldown")
            if not 720+480*last <= new < 720+480*last+640:
                raise ValueError("Not delivered on the dependency block")
            changes.append((last-previous, old, new))
        if word == 2:
            previous = last
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "candidate"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--edited", action="store_true", help="Trim K1 lead and insert a middle pause")
    parser.add_argument("--near-words", action="store_true", help="Replace K1 with six near-word negatives")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    paths = (args.baseline.resolve(), args.candidate.resolve())
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in paths]
    initial = hashes()
    if initial[0] == initial[1]:
        parser.error("Expected distinct replay programs")
    clips = list(feed.field.pair.inputs(args.root).values())
    negatives = None
    if args.near_words:
        negatives = [(label, audio) for group, _, label, audio, _ in human.reviewed(args.root)
                     if group == "near-words"]
    cases = jobs(clips, args.edited, negatives)
    def run(job):
        key, pcm = job
        traces = [] if args.dry_run else [feed.observe([p], "--live-delivery", "block", pcm) for p in paths]
        return key, sha256(pcm).digest(), traces
    digest, totals, changes = sha256(), Counter(), []
    k1_by_second = Counter()
    with ThreadPoolExecutor(4) as pool:
        while block := list(islice(cases, 64)):
            for key, fingerprint, traces in pool.map(run, block):
                digest.update(fingerprint)
                totals["trials"] += 1
                if traces:
                    delta = compare(*traces)
                    ids = [w for w,_ in traces[0][1]]
                    totals["both"] += ids == [2,1]
                    totals["any_k1"] += 1 in ids
                    if 1 in ids:
                        k1_by_second[key[1]] += 1
                    totals["earlier"] += len(delta)
                    if delta:
                        changes.append((key, delta))
    expected = 19 * (6 if args.near_words else 19) * (4 if args.edited else 3)
    if initial != hashes() or totals["trials"] != expected:
        raise ValueError("Build changed or incomplete corpus")
    print(json.dumps(dict(programs=initial, dry_run=args.dry_run, edited=args.edited, near_words=args.near_words,
                          inputs=digest.hexdigest(), totals=totals, k1_by_second=k1_by_second,
                          changes=changes), sort_keys=True))


if __name__ == "__main__":
    main()
