"""Paired G and long second-pair study, including synthetic cut sensitivity."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_gap_study as gap
    from . import pcr02_r1_inner as inner
    from . import pcr02_r1_cut_alignment as alignment
else:
    import pcr02_r1_gap_study as gap
    import pcr02_r1_inner as inner
    import pcr02_r1_cut_alignment as alignment


def cases(bundle):
    clips = gap.FIELD.inputs(bundle/"audio", (bundle/"manifest.jsonl").read_text().splitlines())
    for key, (kind, k, path, _) in sorted(clips.items()):
        if kind != "development" or k not in (0, 1, 2):
            raise ValueError("Expected development bundle")
        buf = BytesIO()
        gap.FIELD.stream(path, key, buf)
        yield f"K{k}", key, k, buf.getvalue()


def cuts(root):
    for name, i, _, pcm in inner.repeats(root):
        for ms in range(30):
            yield name, f"{i}/{ms}", 0, inner.a.padded(pcm, ms)


def cross_cuts(root):
    """Sensitivity, not labeled negatives. A cut can leave a complete phrase."""
    for i, k, clip in gap.cross.sources(root):
        if k != 2:
            continue
        first = clip[:inner.quiet_cut(clip)]
        for tail in (240, 360, 480):
            # Never substitute an entire first half for a requested suffix.
            if len(first) <= tail*32:
                continue
            for silence in (0, 90):
                pcm = first + bytes(silence*32) + first[-tail*32:]
                for offset in range(0, 480, 40):
                    yield f"repeat{tail}", f"{i}/{silence}/{offset}", 0, bytes(offset*2)+inner.a.padded(pcm)


def shortened(root):
    """Repeat the historical 10 ms erasure without moving the suffix."""
    for _, dx, silence, ms, *_, clip in alignment.inputs(root, True):
        if ms == 10:
            padded = inner.a.padded(clip)
            for offset in range(480):
                yield f"erase/{dx}/{silence}", offset, 0, bytes(2*offset) + padded


def first_cuts(root):
    """Six offsets per splice, with a full millisecond sweep on the historical challenge."""
    for key, dx, silence, _, *_, clip in alignment.inputs(root, False):
        step = 1 if key == ("development64", 35) else 5
        for ms in range(0, 30, step):
            yield "cut", [*key, dx, silence, ms], 0, inner.a.padded(clip, ms)


def compare(job, paths):
    name, key, k, pcm = job
    rows = gap.cross.rows
    model = rows.identity(rows.PHASE_GUARD)
    outputs = []
    for exe in paths:
        proc, events = rows.early.clock.audit.replay(exe, model, pcm)
        outputs.append((events, rows.early.trace(proc)))
    labels = [gap.cross.outcome(k, [word for word, _ in events]) for events, _ in outputs]
    return name, key, "/".join(labels), outputs if outputs[0] != outputs[1] else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bundle", type=Path)
    mode.add_argument("--repeat-root", type=Path)
    mode.add_argument("--cross-cuts", type=Path)
    mode.add_argument("--shorten-root", type=Path, help="Scan the two fixed-length 10 ms erasures")
    mode.add_argument("--first-cuts", type=Path, help="Scan 224 synthetic splices at multiple offsets")
    for name in ("baseline", "candidate"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    paths = [p.resolve(strict=True) for p in (args.baseline, args.candidate)]
    binaries = [sha256(p.read_bytes()).hexdigest() for p in paths]
    if binaries[0] == binaries[1]:
        raise ValueError("Expected distinct programs")
    if args.bundle:
        jobs, expected = list(cases(args.bundle)), None
    elif args.shorten_root:
        jobs, expected = list(shortened(args.shorten_root)), 960
    elif args.first_cuts:
        jobs, expected = list(first_cuts(args.first_cuts)), 1680
    elif args.cross_cuts:
        jobs, expected = list(cross_cuts(args.cross_cuts)), 744
    else:
        jobs, expected = list(cuts(args.repeat_root)), 900
    if not jobs or (expected is not None and len(jobs) != expected):
        raise ValueError("Unexpected job count")
    report = dict(binaries=binaries, planned=len(jobs), dry_run=args.dry_run,
                  inputs=sha256(b"".join(sha256(j[-1]).digest() for j in jobs)).hexdigest())
    if args.cross_cuts:
        report["skipped_short"] = 12*3*2*12 - len(jobs)
    if not args.dry_run:
        changed, totals = [], defaultdict(Counter)
        with ThreadPoolExecutor(4) as pool:
            for name, key, labels, diff in pool.map(lambda j: compare(j, paths), jobs):
                totals[name][labels] += 1
                if diff:
                    changed.append((name, key, diff))
        if binaries != [sha256(p.read_bytes()).hexdigest() for p in paths]:
            raise ValueError("Replay changed")
        report.update(totals=totals, changed=changed)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
