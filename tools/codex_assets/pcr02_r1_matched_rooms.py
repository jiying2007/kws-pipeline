"""Compare K1 and its Wu near-word with the same simulated reflections per voice."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .pcr02_r1_probe import sources
    from .pcr02_r1_room_veto import FOLDED, PACK, a, bounds, frames, identity, scene_seed
else:
    from pcr02_r1_probe import sources
    from pcr02_r1_room_veto import FOLDED, PACK, a, bounds, frames, identity, scene_seed


def seeds(cases):
    known = [scene_seed(cases[113][2], 3), scene_seed(cases[117][2], 1)]
    if cases[113][:2] != ("Vivian", 0) or cases[117][:2] != ("Dylan", 0):
        raise ValueError("Wrong anchor voices")
    fresh = [int.from_bytes(sha256(b"matched-room-v1"+bytes([i])).digest()[:4], "big")
             for i in range(12)]
    if len(set(known + fresh)) != 14:
        raise ValueError("Repeated seed")
    return known + fresh


def compare(before, after, rows):
    if before and (len(before) != 1 or before[0][0] != 1):
        raise ValueError("Requires isolated single K1 events")
    if after and after != before:
        raise ValueError("Unexpected event, replacement or peak shift")
    result = Counter(trials=1, base=int(bool(before)), retained=int(bool(after)))
    if after:
        _, _, end = after[0]
        j, rem = divmod(end-720, 480)
        if rem or not 0 <= j < len(rows):
            raise ValueError("Invalid terminal peak")
        row = rows[j]
        other, = set(row) - {0, 1027, 1401, 1462, 2093}
        if max(row.values()) != row[2093]:
            raise ValueError("Expected WO")
        margin = row[2093]-row[other]
        result.update(weak=int(margin <= 4),
                      targeted=int(margin <= 4 and other in (2382, 2018, 2494, 1600)))
    return result


def phase_rooms(previous):
    rooms = [int.from_bytes(sha256(b"matched-room-subms-v1" + bytes([i])).digest()[:4], "big")
             for i in range(1, 16)]
    if len(set(rooms)) != len(rooms) or set(previous).intersection(rooms):
        raise ValueError("Room seed reused")
    return rooms


def offsets(shift):
    if not 0 <= shift < 16:
        raise ValueError("Expected a sub-millisecond offset")
    return [(ms, extra) for ms in range(0, 30, 5) for extra in ((0, shift) if shift else (0,))]


def run(job):
    paths, seed, i, pcm, shift = job
    views = a.render(pcm, seed)
    for_view = {}
    for key in ("room", "room_motor"):
        audio = views[key]
        counts = defaultdict(Counter)
        for ms, extra in offsets(shift):
            data = bytes(2*extra) + a.padded(audio, ms)
            pair = []
            for exe in paths:
                ids, result = a.run(exe, data, expected_model=FOLDED)
                if identity(result) != (FOLDED, PACK):
                    raise ValueError("Unexpected model or pack")
                if not pair:
                    trace = frames(result.stderr, len(data)//2)
                pair.append(bounds(result, ids))
            counts["shifted" if extra else "grid"].update(compare(*pair, trace))
        for_view[key] = (sha256(audio).hexdigest(), counts)
    return seed, i, for_view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "replay", "candidate"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sub-ms", action="store_true",
                        help="Pair the 5 ms grid with 1 to 15 additional samples in 15 new rooms")
    args = parser.parse_args()
    cases, excluded = sources(args.root)
    paths = (args.replay.resolve(), args.candidate.resolve())

    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in paths]

    initial = hashes()
    if initial[0] == initial[1]:
        parser.error("Use distinct builds")
    rooms = seeds(cases)
    if args.sub_ms:
        rooms = phase_rooms(rooms)
    jobs = [(paths, seed, i, cases[i][2], j if args.sub_ms else 0)
            for j, seed in enumerate(rooms, 1) for i in sorted(cases)]
    report = dict(binaries=initial, seeds=rooms, excluded=excluded, dry_run=args.dry_run,
                  planned_pairs=(24 if args.sub_ms else 12)*len(jobs))
    if not args.dry_run:
        groups = defaultdict(Counter)
        scenes = sha256()
        records = {}
        with ProcessPoolExecutor(4) as pool:
            for seed, i, views in pool.map(run, jobs):
                voice, label, _ = cases[i]
                subset = "anchor" if seed in rooms[:2] else "fresh"
                for key, (digest, by_offset) in views.items():
                    scenes.update(bytes.fromhex(digest))
                    for mode, counts in by_offset.items():
                        group = mode if args.sub_ms else subset
                        groups[f"{group}/{voice}/{label}"].update(counts)
                        if args.sub_ms:
                            if counts["base"] != counts["retained"]:
                                records[f"{seed}/{i}/{key}/{mode}"] = counts
                        else:
                            records[f"{seed}/{i}/{key}"] = counts
        if hashes() != initial:
            raise ValueError("Changed binary")
        report.update(groups=groups, records=records, scene_sha256=scenes.hexdigest())
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
