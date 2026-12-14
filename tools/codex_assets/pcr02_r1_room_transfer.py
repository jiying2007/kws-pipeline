"""Compare two R1 decoders on far-field renderings disjoint from the 20 scene sources."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .pcr02_r1_boundary import a, bounds
    from .pcr02_r1_blocks import FOLDED, PACK, identity
else:
    from pcr02_r1_boundary import a, bounds
    from pcr02_r1_blocks import FOLDED, PACK, identity


def sources(clean, reviewed):
    scene = {p: word for word, p in clean.values()}
    seen = set()
    for group, i, label, pcm, verdict in reviewed:
        if pcm in seen or label not in (0, 1, 2) or verdict not in ("accepted", "rejected"):
            raise ValueError("Duplicate or unreviewed source")
        seen.add(pcm)
        if pcm in scene:
            if scene[pcm] != label:
                raise ValueError("Scene label mismatch")
            continue
        yield group, i, label, pcm, verdict
    if not scene.keys() <= seen:
        raise ValueError("Missing original scene source")


def scene_seed(pcm, trial):
    return int.from_bytes(sha256(b"kws-room-transfer-v1" + bytes([trial]) + pcm).digest()[:4], "big")


def metrics(label, before, after):
    counts = a.compare(label, [e[0] for e in before], [e[0] for e in after])
    counts["changed"] = int(before != after)
    counts["added_events"] = sum((Counter(after)-Counter(before)).values())
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "candidate"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true",
                        help="Verify source split, build hashes and seeds without rendering or inference")
    args = parser.parse_args()
    clean, _ = a.load(args.root)
    cases = list(sources(clean, a.reviewed(args.root)))
    if len(clean) != 20 or len(cases) != 110:
        raise ValueError("Unexpected development split")
    paths = (args.baseline.resolve(), args.candidate.resolve())
    def binaries():
        return [sha256(p.read_bytes()).hexdigest() for p in paths]
    digests = binaries()
    if digests[0] == digests[1]:
        parser.error("Use distinct builds")
    totals, changes = defaultdict(Counter), []
    offsets = range(0, 30, 5)
    jobs = [(case, trial) for case in cases for trial in range(2)]
    seeds = [scene_seed(case[3], trial) for case, trial in jobs]
    if len(set(seeds)) != len(jobs):
        raise ValueError("Duplicate room seeds")
    if args.dry_run:
        print(json.dumps(dict(sources=len(cases), planned_scenes=len(jobs), offsets=list(offsets),
                              binaries=digests, dry_run=True)))
        return

    def job(item):
        (group, i, label, pcm, verdict), trial = item
        seed = scene_seed(pcm, trial)
        audio = a.render(pcm, seed)["room_motor"]
        rows = Counter()
        for ms in offsets:
            data = a.padded(audio, ms)
            pair = []
            for path in paths:
                ids, result = a.run(path, data, expected_model=FOLDED)
                if identity(result) != (FOLDED, PACK):
                    raise ValueError("Unexpected frontend")
                pair.append(bounds(result, ids))
            rows.update(metrics(label, *pair))
        return (group, i, label, verdict, trial, seed, sha256(audio).hexdigest(), rows)

    records = []
    with ThreadPoolExecutor(4) as pool:
        for group, i, word, verdict, trial, seed, digest, rows in pool.map(job, jobs):
            records.append([group, i, word, verdict, trial, seed, digest])
            totals[f"{verdict}/{word}"].update(rows)
            if rows["changed"]:
                changes.append([group, i, word, verdict, trial, rows])
    if digests != binaries():
        raise ValueError("Changed replay")
    print(json.dumps(dict(sources=len(cases), scenes=len(records), offsets=list(offsets),
        binaries=digests, dry_run=args.dry_run, totals=totals, changes=changes,
        scene_sha256=sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()),
        sort_keys=True))


if __name__ == "__main__":
    main()
