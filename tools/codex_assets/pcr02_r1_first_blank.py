"""Sensitivity to synthetic first-pair cuts. Do not infer ground truth from energy cuts."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_k2_rooms as k
    from .pcr02_r1_rhythm import quiet_cut
else:
    import pcr02_r1_k2_rooms as k
    from pcr02_r1_rhythm import quiet_cut

s = k.s


def edits(pcm, extra=False, challenge=False):
    if extra and challenge:
        raise ValueError("Select a single cut set")
    middle = quiet_cut(pcm)
    cut = quiet_cut(pcm[:middle])
    offsets, gaps = ((-30, 30), (60, 180)) if extra else ((-60, 0, 60), (0, 120))
    prefix = b""
    if challenge:
        offsets, gaps = (-45, 45), (90, 150)
        prefix = bytes(2 * 7)
    for dx in offsets:
        left = cut + dx*32
        if not 0 < left < middle < len(pcm):
            raise ValueError("Invalid energy split")
        for gap in gaps:
            yield dx, gap, prefix + pcm[:left] + bytes(32*gap) + pcm[middle:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "candidate"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--raw-xiao", action="store_true",
                        help="Check unconstrained XIAO-only candidate against varied baseline")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--extra", action="store_true",
                       help="Use different cut points and silence lengths for transfer checks")
    group.add_argument("--challenge", action="store_true",
                       help="Use +/-45 ms cuts, 90/150 ms gaps and seven leading samples")
    args = parser.parse_args()
    paths = (args.baseline, args.candidate)
    models = (s.t.FOLDED, s.RAW_XIAO if args.raw_xiao else s.t.FOLDED)
    def hashes():
        return [sha256(path.read_bytes()).hexdigest() for path in paths]
    binaries = hashes()
    if binaries[0] == binaries[1]:
        parser.error("Use distinct binaries")
    cases = k.select(s.a.load(args.root)[0], s.a.reviewed(args.root), s.v.sources(args.root)[0])
    clips = [(key, dx, gap, clip) for key, (_, label, pcm) in sorted(cases.items())
             if label == 2 for dx, gap, clip in edits(pcm, args.extra, args.challenge)]
    if len(clips) != (64 if args.extra or args.challenge else 96):
        raise ValueError("Unexpected first-pair controls")
    report = dict(dry_run=args.dry_run, extra=args.extra, challenge=args.challenge,
                  binaries=binaries, planned=len(clips)*30,
                  digest=sha256(b"".join(sha256(c[-1]).digest() for c in clips)).hexdigest())

    def evaluate(item):
        key, dx, gap, audio = item
        counts, changes = defaultdict(Counter), []
        for ms in range(30):
            pcm = s.a.padded(audio, ms)
            pair = []
            for path, model in zip(paths, models):
                ids, proc = s.a.run(path, pcm, expected_model=model)
                if s.t.identity(proc) != (model, s.t.PACK):
                    raise ValueError("Identity mismatch")
                pair.append(s.t.bounds(proc, ids))
            counts["all"].update(s.t.metrics(0, *pair))
            counts[f"{dx}/{gap}"].update(s.t.metrics(0, *pair))
            if pair[0] != pair[1]:
                changes.append((key, dx, gap, ms, *pair))
        return counts, changes

    if not args.dry_run:
        totals, changed = defaultdict(Counter), []
        with ThreadPoolExecutor(4) as pool:
            for counts, changes in pool.map(evaluate, clips):
                for name, values in counts.items():
                    totals[name].update(values)
                changed.extend(changes)
        if hashes() != binaries:
            raise ValueError("Executable drift")
        report.update(totals=totals, changed=changed)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
