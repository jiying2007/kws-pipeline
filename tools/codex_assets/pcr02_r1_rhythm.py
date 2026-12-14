"""Stress repeated K2 under asymmetric tempo changes, with a split unity control."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import struct

if __package__:
    from .pcr02_r1_tempo import transform, development_clips, replay
else:
    from pcr02_r1_tempo import transform, development_clips, replay


RATES = ((100, 100), (90, 110), (110, 90), (80, 125), (125, 80))
EXTRA_RATES = ((80, 110), (80, 150), (90, 125), (110, 80), (150, 80), (125, 90))


def quiet_cut(pcm):
    """Center of the quietest 20 ms window in the middle third, in bytes."""
    if len(pcm) < 1920 or len(pcm) % 2:
        raise ValueError("Expected at least 60 ms of PCM16")
    n = len(pcm)//2
    def key(i):
        energy = sum(x*x for x in struct.unpack_from("<320h", pcm, 2*(i-160)))
        return energy, abs(2*i-n)
    return 2*min(range(n//3, 2*n//3+1, 80), key=key)


def compare(before, after):
    old, new = before == [2], after == [2]
    return Counter(trials=1, baseline=int(old), candidate=int(new),
                   lost=int(old and not new), gained=int(new and not old),
                   unexpected=int(bool(after) and not new))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "candidate", "ffmpeg"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--extra", action="store_true", help="Run the six additional pairs only")
    args = parser.parse_args()
    programs = [p.resolve(strict=True) for p in (args.baseline, args.candidate, args.ffmpeg)]
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in programs]
    initial = hashes()
    if initial[0] == initial[1]:
        parser.error("Expected distinct decoders")
    cases = [(i, pcm, quiet_cut(pcm)) for i, (word, pcm) in
             enumerate(development_clips(args.root)) if word == 2]
    if len(cases) != 35:
        raise ValueError("Unexpected K2 corpus")
    rates = EXTRA_RATES if args.extra else RATES
    report = dict(programs=initial, clips=len(cases), rates=rates, inference=not args.dry_run)

    def probe(item):
        i, pcm, cut = item
        data = transform(pcm[:cut], left, programs[2]) + transform(pcm[cut:], right, programs[2])
        counts, changed = Counter(), []
        for ms in (0, 10, 20):
            audio = bytes(32*ms) + data + bytes(8960)
            old, new = [replay(p, audio) for p in programs[:2]]
            counts.update(compare(old, new))
            if old != new:
                changed.append([i, ms, old, new])
        return sha256(data).digest(), counts, changed

    if not args.dry_run:
        with ThreadPoolExecutor(3) as pool:
            for left, right in rates:
                digest, counts, changed = sha256(), Counter(), []
                for key, row, delta in pool.map(probe, cases):
                    digest.update(key)
                    counts.update(row)
                    changed.extend(delta)
                report[f"{left}-{right}"] = dict(digest=digest.hexdigest(), counts=counts,
                                                  changed=changed)
    if hashes() != initial:
        raise ValueError("Program changed during evaluation")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
