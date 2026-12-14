"""Offline K2 interruption sensitivity. Splices are not natural negative labels."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import struct

if __package__:
    from .pcr02_r1_rhythm import quiet_cut, development_clips, replay
else:
    from pcr02_r1_rhythm import quiet_cut, development_clips, replay


def fragment(pcm, ms):
    """Maximum energy on a 10 ms grid, preserving original PCM."""
    width = ms // 10
    if not width or ms % 10 or ms < 0 or len(pcm) % 2 or len(pcm) < ms * 32:
        raise ValueError("Invalid fragment")
    energy = [sum(v*v for v in frame)
              for frame in struct.iter_unpack("<160h", pcm[:len(pcm)//320*320])]
    start = max(range(len(energy)-width+1), key=lambda i: sum(energy[i:i+width]))
    if not any(energy[start:start+width]):
        raise ValueError("Silent source")
    return pcm[320*start:320*(start+width)]


def jobs(clips, ms):
    k2 = [(i, data) for i, (w, data) in enumerate(clips) if w == 2]
    negatives = [(i, data) for i, (w, data) in enumerate(clips) if not w]
    if len(k2) != 35 or len(negatives) != 60:
        raise ValueError("Expected development corpus")
    for j, (i, pcm) in enumerate(k2):
        cut = quiet_cut(pcm)
        # Same source and offset schedule for each length. Zero and silence
        # controls don't repeat identical inputs for different donors.
        for offset in (0, 10, 20):
            for n in range(4 if ms > 0 else 1):
                donor, src = negatives[(j*4+n) % len(negatives)]
                middle = fragment(src, ms) if ms > 0 else bytes(-32*ms)
                yield i, offset, donor if ms > 0 else None, (
                    bytes(32*offset) + pcm[:cut] + middle + pcm[cut:] + bytes(8960))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "candidate"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    paths = [p.resolve(strict=True) for p in (args.baseline, args.candidate)]
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in paths]
    initial = hashes()
    if initial[0] == initial[1]:
        parser.error("Expected distinct programs")
    clips = development_clips(args.root)

    def probe(job):
        i, offset, donor, data = job
        a, b = [replay(p, data) for p in paths]
        counts = Counter(baseline=int(a == [2]), candidate=int(b == [2]),
                         added=int(not a and b == [2]), lost=int(a == [2] and not b),
                         other=int(any(row not in ([], [2]) for row in (a, b))))
        return counts, [i, offset, donor, a, b] if a != b else None

    report = dict(programs=initial, inference=not args.dry_run, groups={})
    with ThreadPoolExecutor(3) as pool:
        for ms in (0, -120, 120, -210, 210):
            batch = list(jobs(clips, ms))
            group = dict(trials=len(batch),
                         digest=sha256(b"".join(sha256(job[-1]).digest() for job in batch)).hexdigest())
            if not args.dry_run:
                counts, changed = Counter(), []
                for row, change in pool.map(probe, batch):
                    counts.update(row)
                    if change:
                        changed.append(change)
                group.update(counts=counts, changed=changed)
            report["groups"][ms] = group
    if initial != hashes():
        raise ValueError("Changed binary")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
