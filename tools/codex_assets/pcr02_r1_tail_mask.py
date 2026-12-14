"""Offline causal controls on clip 128. Never apply these masks to live audio."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

if __package__:
    from . import pcr02_r1_active_tail as tail
    from .pcr02_r1_slow_retry import parse
else:
    import pcr02_r1_active_tail as tail
    from pcr02_r1_slow_retry import parse


def mask(data, start, stop):
    if not 0 <= start < stop <= len(data)//32:
        raise ValueError("Invalid interval")
    return data[:32*start]+bytes(32*(stop-start))+data[32*stop:]


def scores(lines, frames):
    rows = []
    for line in lines:
        if not line.startswith("WO "):
            continue
        _, frame, best, deficit, lead = line.split()
        best, deficit, lead = int(best), float(deficit), float(lead)
        if (int(frame) != len(rows) or best not in range(6)
                or not math.isfinite(deficit) or not math.isfinite(lead)):
            raise ValueError("Invalid score trace")
        rows.append((best, deficit, lead))
    if len(rows) != frames:
        raise ValueError("Incomplete score trace")
    return rows


def diagnose(rows):
    peaks = [(i, w) for i, (w, _, _) in enumerate(rows)
             if w and (i == 0 or w != rows[i-1][0])]
    if peaks[:3] != [(16, 3), (23, 4), (33, 3)]:
        raise ValueError("Changed K2 prefix")
    # Maximum WO margin over both blank and the best remaining class.
    margin, i = max((min(-rows[i][1], rows[i][2]), i) for i in range(34, 43))
    return [i, *rows[i], margin], [i for i, w in peaks[3:] if w == 4]


def run(binary, retry, clips, tails):
    label, audio = clips[128]
    if label != 2 or len(audio) != 17833*2:
        raise ValueError("Unexpected target")
    active = None
    def probe(job):
        s, gap, interval = job
        suffix = bytes(gap*32) + tails[s][:32*(480-gap)]
        data = audio + (mask(suffix, *interval) if interval else suffix)
        words, ends, _, current = tail.evaluate(binary, data, False)
        if words not in ([], [label]):
            raise ValueError("Unexpected event")
        p = subprocess.run([retry, "--trace-wo"], input=data, capture_output=True,
                           timeout=30, check=True, text=False)
        parse(p.stdout.decode(), len(data)//2, list(zip(words, ends)))
        rows = scores(p.stderr.decode().splitlines(), (len(data)//2-720)//480+1)
        detail, winners = diagnose(rows)
        return job, ends, detail, winners, current

    base, misses, trace, masks = {}, [], [], {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for job, ends, detail, winners, current in pool.map(
                probe, [(s, g, None) for s in range(len(tails)) for g in range(0, 81, 5)]):
            active = tail.field.check_identity(current, active)
            s, gap, _ = job
            base[s, gap] = ends
            trace.append((job, ends, detail, winners))
            if not ends:
                misses.append([s, gap, detail, winners])
        primary = tail.field.evidence_digest([(s, g, e) for (s, g), e in base.items()])
        intervals = [(0, 40), (40, 80), (80, 120), (120, 160), (160, 480), (0, 160)]
        for interval in intervals:
            counts = Counter()
            for job, ends, detail, winners, current in pool.map(
                    probe, [(s, g, interval) for s, g in base]):
                tail.field.check_identity(current, active)
                previous = base[job[:2]]
                if not previous:
                    counts["restored" if ends else "still_missing"] += 1
                elif not ends:
                    counts["lost"] += 1
                elif previous != ends:
                    counts["moved"] += 1
                else:
                    counts["stable"] += 1
                trace.append((job, ends, detail, winners))
            masks["%d-%d" % interval] = counts
    return dict(model=active[0], pack=active[1], misses=misses, masks=masks,
                original_sha256=primary, trace_sha256=tail.field.evidence_digest(trace),
                winning_frames=Counter(str(row[3]) for row in trace[:len(base)] if row[1]))


def prefix_cuts(binary, retry, clips, tails):
    """Offline probe. Use the third peak's dependency endpoint, not the file end."""
    audio = clips[128][1]
    def trial(item):
        s, gap, delay = item
        source = audio + bytes(gap*32) + tails[s][:32*(480-gap)]
        stop = 720 + 480*33 + 16*delay
        data = source[:2*stop] + bytes(2*(len(source)//2-stop))
        words, ends, _, current = tail.evaluate(binary, data, False)
        if words not in ([], [2]):
            raise ValueError("Unexpected word")
        p = subprocess.run([retry, "--trace-wo"], input=data, capture_output=True,
                           check=True, timeout=30)
        parse(p.stdout.decode(), len(data)//2, list(zip(words, ends)))
        rows = scores(p.stderr.decode().splitlines(), (len(data)//2-720)//480+1)
        _, winners = diagnose(rows)
        return item, ends, winners, current

    # Collapse byte-identical prefixes to avoid treating duplicates as independent.
    groups = {}
    for delay in (0, 30, 60, 75, 80, 90, 120):
        cut = 720 + 480*33 + 16*delay
        for s, suffix in enumerate(tails):
            for gap in range(0, 81, 5):
                prefix = (audio+bytes(gap*32)+suffix)[:2*cut]
                groups.setdefault((delay, sha256(prefix).digest()), []).append((s, gap, delay))
    active, results, trace = None, {}, []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for items, (job, ends, winners, current) in zip(
                groups.values(), pool.map(trial, [g[0] for g in groups.values()])):
            active = tail.field.check_identity(current, active)
            row = results.setdefault(job[2], Counter())
            row["unique"] += 1
            row["unique_hits"] += bool(ends)
            row["cases"] += len(items)
            row["hits"] += len(items) if ends else 0
            trace.append((items, ends, winners))
    return dict(model=active[0], pack=active[1], cuts=results,
                trace_sha256=tail.field.evidence_digest(trace))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "replay", "retry"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--prefix-cuts", action="store_true", help="Replace input after the third peak plus a delay")
    args = parser.parse_args()
    binaries = [p.resolve(strict=True) for p in (args.replay, args.retry)]
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in binaries]
    clips, tails = tail.development_clips(args.root), tail.greetings(args.root)
    report = dict(binaries=hashes(), inference=not args.dry_run,
                  audio=sha256(clips[128][1]).hexdigest(), suffix=sha256(b"".join(tails)).hexdigest())
    if not args.dry_run:
        report.update((prefix_cuts if args.prefix_cuts else run)(*binaries, clips, tails))
        if report["binaries"] != hashes():
            raise ValueError("Changed binary")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
