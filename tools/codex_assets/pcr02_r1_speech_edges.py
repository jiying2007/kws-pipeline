"""Paired live replay with human negative speech around synthetic development clips."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_cross_source as cross
    from .pcr02_r1_stress import load
else:
    import pcr02_r1_cross_source as cross
    from pcr02_r1_stress import load


def excerpts(names, audio):
    # Separate recordings per edge. Retain the central 600 ms at native level.
    chosen = []
    for name in sorted(names):
        data = audio[name]
        if len(data) >= 19200:
            start = (len(data) - 19200) // 4 * 2
            chosen.append(data[start:start + 19200])
            if len(chosen) == 2:
                return chosen
    raise ValueError("Missing speech context")


def variants(left, right, clip, ms, gap):
    if len(left) != len(right) or len(left) != 19200 or not 0 <= gap < 600:
        raise ValueError("Unexpected context")
    n = gap * 32
    prefix = bytes(ms * 32) + left[:len(left)-n] + bytes(n)
    suffix = bytes(n) + right[n:]
    for name, a, b in (("quiet", False, False), ("before", True, False),
                       ("after", False, True), ("both", True, True)):
        yield name, (prefix if a else bytes(len(prefix))) + clip + (suffix if b else bytes(len(suffix)))


def classify(label, start, stop, events, bounds):
    if [w for w, _ in events] != [w for w, _, _ in bounds]:
        raise ValueError("Trace mismatch")
    result = cross.outcome(label, [w for w, _ in events])
    if result == "hit":
        _, a, b = bounds[0]
        if not (start < 720 + 480*a <= stop and a <= b and 720 + 480*b <= stop + 4800):
            return "outside"
    return result


def suffix_grid(edges, clip):
    """Shift identical following speech in a fixed-length observation window."""
    for phase in range(0, 30, 2):
        prefix = bytes((600 + phase)*32)
        start = len(prefix)//2
        stop = start + len(clip)//2
        for j, (_, right) in enumerate(edges):
            for gap in (None, 0, 30, 60, 90, 120):
                n = len(right) if gap is None else gap*32
                data = prefix + clip + bytes(n) + right[:len(right)-n]
                yield phase, j, 2, start, stop, "quiet" if gap is None else str(gap), data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gap-ms", type=int, choices=(0, 120), default=0)
    mode.add_argument("--suffix-grid", action="store_true", help="Cross source 128 with all suffixes and phases")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    groups, pcm = load(args.root / "himia-hardneg-20260928")
    edges = [excerpts(groups[s], pcm) for s in sorted(groups)]
    if len(edges) != 15 or len({wave for pair in edges for wave in pair}) != 30:
        raise ValueError("Unexpected speaker coverage")
    del pcm
    clips = cross.sources(args.root)
    jobs = []
    if args.suffix_grid:
        clip, = [p for i, k, p in clips if i == 128 and k == 2]
        jobs.extend(suffix_grid(edges, clip))
    for j, (left, right) in enumerate([] if args.suffix_grid else edges):
        ms = j * 2
        for i, k, clip in clips:
            start = 9600 + ms * 16
            for mode, data in variants(left, right, clip, ms, args.gap_ms):
                jobs.append((j, i, k, start, start + len(clip)//2, mode, data))
    digest = sha256(args.replay.read_bytes()).hexdigest()
    report = dict(inputs=sha256(b"".join(sha256(job[-1]).digest() for job in jobs)).hexdigest(),
                  replay=digest, gap_ms=None if args.suffix_grid else args.gap_ms,
                  suffix_grid=args.suffix_grid, planned=len(jobs), dry_run=args.dry_run)
    if not args.dry_run:
        rows = cross.rows
        model = rows.identity(rows.PHASE_GUARD)

        def probe(job):
            j, i, k, start, stop, mode, data = job
            proc, events = rows.early.clock.audit.replay(args.replay, model, data)
            result = classify(k, start, stop, events, rows.early.trace(proc))
            return (j, i, k), mode, result

        paired = defaultdict(dict)
        totals = defaultdict(Counter)
        changes = []
        with ThreadPoolExecutor(4) as pool:
            for key, mode, result in pool.map(probe, jobs):
                paired[key][mode] = result
                totals[f"K{key[2]}/{mode}"][result] += 1
        for (j, i, k), states in paired.items():
            if len(set(states.values())) > 1 or set(states.values()) - {"quiet", "hit", "miss"}:
                changes.append([j, i, k, states])
        if sha256(args.replay.read_bytes()).hexdigest() != digest:
            raise ValueError("Replay changed")
        report.update(totals=totals, changes=changes)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
