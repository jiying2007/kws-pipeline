"""Check K2 at negative joins and after a non-target prefix, on development PCM only."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_stream as stream, pcr02_r1_tail as tail, pcr02_pending_native as native
    from .pcr02_r1_rhythm import quiet_cut, transform
else:
    import pcr02_r1_stream as stream
    import pcr02_r1_tail as tail
    import pcr02_pending_native as native
    from pcr02_r1_rhythm import quiet_cut, transform

ENDS = (3484560, 11418000, 15291600, 42350160, 54773520, 67582800, 86417520, 86946960)
PREFIXES = (45, 57, 42, 126, 26, 75)


def splice(data, ends, end, gap, early):
    """Keep the original 120 ms clock at both sides of the added gap."""
    i = bisect_left(ends, end)
    if i < 4 or i >= len(data) or gap < 0 or gap % 120:
        raise ValueError("Invalid junction or phase")
    start = ends[i-5] if i > 4 else 0
    origin = start//1920*1920
    pcm = bytearray((start-origin)*2)
    for j in range(i-4, i+1):
        if j == i-int(early):
            pcm.extend(bytes(32*gap))
        pcm.extend(data[j][1])
    return bytes(pcm), end-origin+16*gap


def joins(root):
    _, data = next(stream.negative_pairs(root, 130))
    ends = list(accumulate(len(x)//2 for _, x in data))
    for number, end in enumerate(ENDS):
        for gap in (0, 120, 240, 480):
            for early in ((True, False) if gap else (True,)):
                name = ("early" if early else "late") + str(gap)
                pcm, expected = splice(data, ends, end, gap, early)
                yield name, number, pcm, expected


def variants(audio, ffmpeg):
    cut = quiet_cut(audio)
    if ffmpeg is None:
        # Approximate the first syllable boundary, without transcript alignment.
        left = quiet_cut(audio[:cut])
        for gap in (120, 180, 240):
            yield f"first{gap}", audio[:left]+bytes(32*gap)+audio[left:]
    else:
        yield "natural", audio
        yield "pause", audio[:cut]+bytes(32*360)+audio[cut:]
        yield "tempo", transform(audio[:cut], 80, ffmpeg)+transform(audio[cut:], 125, ffmpeg)


def targets(clips, ffmpeg):
    for i, (label, audio) in enumerate(clips):
        if label != 2:
            continue
        for group, target in variants(audio, ffmpeg):
            for prev in PREFIXES:
                if clips[prev][0]:
                    raise ValueError("Prefix must be negative")
                prefix = clips[prev][1]
                for ms in (0, 10, 20):
                    start = len(prefix)//2
                    lead = (-start % 480) + 16*ms
                    pcm = bytes(2*lead) + prefix + target + bytes(8960)
                    yield group, (prev, i, ms), pcm, (start+lead, start+lead+len(target)//2)


def score(events, region):
    if isinstance(region, int):
        return sum(w == 2 and abs(e-region) <= 4800 for w, _, e, _ in events)
    start, stop = region
    words = [w for w, b, e, _ in events if start < b <= stop and e <= stop+4480]
    return int(words == [2])


def compare(job, paths, tempo=False):
    group, key, pcm, region = job
    results = []
    for path in paths:
        if tempo:
            if __package__:
                from .pcr02_r1_tempo_pack import fit, PACK
            else:
                from pcr02_r1_tempo_pack import fit, PACK
            _, proc = fit.s.a.run(path, pcm, "--delivery", expected_model=PACK)
            if native.identity(proc) != (PACK, native.PACK):
                raise ValueError("Unexpected tempo model or frontend")
        else:
            proc, _ = native.delivery(path, pcm)
        results.append(tail.parse_delivery(proc, pcm))
    if group == "early0" and not any(w == 2 and e == region for w, _, e, _ in results[0]):
        raise ValueError("Seed 130 baseline event missing")
    a, b = (score(events, region) for events in results)
    counts = Counter(trials=1, base=a, candidate=b, lost=int(a>b), gained=int(b>a),
                     base_events=len(results[0]), events=len(results[1]))
    return group, key, counts, results if results[0] != results[1] else None


def check_configs(base, candidate):
    """Compare sibling CMake caches, allowing only the two experimental switches."""
    def options(cache):
        values = {}
        for line in cache.splitlines():
            if not line.startswith("PCR02_"):
                continue
            key, value = line.split("=", 1)
            name, _ = key.split(":")
            if name in values:
                raise ValueError("Duplicate option " + name)
            values[name] = value
        if values.get("PCR02_R1_K1_LIMIT") not in ("12", "16", "20"):
            raise ValueError("Expected K1 limit")
        for name in ("K2_WEAK_X", "K2_LEADING_WO", "K2_LEADING_FIRST_ONLY"):
            values.setdefault("PCR02_R1_"+name, "OFF")
        return values
    a, b = options(base), options(candidate)
    changes = {key: (a.get(key), b.get(key)) for key in a.keys() | b.keys()
               if a.get(key) != b.get(key)}
    allowed = {"PCR02_R1_K2_LEADING_WO", "PCR02_R1_K2_LEADING_FIRST_ONLY"}
    if (not changes or changes.keys() - allowed or set(changes.values()) != {("OFF", "ON")}
            or b["PCR02_R1_K2_LEADING_WO"] != "ON"):
        raise ValueError("Unexpected PCR02 options: " + ", ".join(sorted(changes)))
    return dict(k1_limit=int(a["PCR02_R1_K1_LIMIT"]), enabled=sorted(changes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("root", "baseline", "candidate"):
        parser.add_argument("--"+opt, type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ffmpeg", type=Path, help="Instead test K2 positives with six preceding negatives")
    group.add_argument("--first-gap", action="store_true",
                       help="Test prefixed K2 with a pause within the first half")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tempo", action="store_true", help="Use the pinned tempo model on both sides of prefix trials")
    parser.add_argument("--check-build", action="store_true",
                        help="Compare PCR02 options in adjacent CMakeCache.txt files")
    args = parser.parse_args()
    if args.tempo and not (args.ffmpeg or args.first_gap):
        parser.error("The fixed seed 130 events require the original model")
    paths = args.baseline.resolve(), args.candidate.resolve()
    caches = [p.with_name("CMakeCache.txt") for p in paths] if args.check_build else []
    snapshots = [p.read_bytes() for p in caches]
    config = check_configs(*(data.decode() for data in snapshots)) if caches else None
    cache_hashes = [sha256(data).hexdigest() for data in snapshots]
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in (*paths, args.ffmpeg) if p]
    initial = hashes()
    if initial[0] == initial[1]:
        parser.error("Expected distinct programs")
    positive = args.ffmpeg or args.first_gap
    jobs = list(targets(stream.development_clips(args.root), args.ffmpeg)
                if positive else joins(args.root))
    if len(jobs) != (1890 if positive else 56):
        raise ValueError("Incomplete input set")
    report = dict(binaries=initial, dry_run=args.dry_run, trials=len(jobs), tempo=args.tempo,
                  pcm_sha256=sha256(b"".join(sha256(j[2]).digest() for j in jobs)).hexdigest())
    if config:
        report.update(config=config, cache_hashes=cache_hashes)
    if not args.dry_run:
        counts, changes = defaultdict(Counter), defaultdict(list)
        with ThreadPoolExecutor(4) as pool:
            for name, key, row, delta in pool.map(lambda job: compare(job, paths, args.tempo), jobs):
                counts[name].update(row)
                if delta:
                    changes[name].append((key, delta))
        report.update(counts=counts, changes=changes)
    if cache_hashes != [sha256(p.read_bytes()).hexdigest() for p in caches]:
        raise ValueError("Changed build options")
    if initial != hashes():
        raise ValueError("Changed executable")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
