"""Host-only WO score sensitivity with protected K1 suffix and exact zero control."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import struct

if __package__:
    from . import pcr02_r1_suffix_transfer as transfer
    from . import pcr02_r1_long_pair as pair
else:
    import pcr02_r1_suffix_transfer as transfer
    import pcr02_r1_long_pair as pair

edge = transfer.edge
rows = edge.cross.rows
early = rows.early
BASE = "012b1261bf5e9f28f00e7548f65e49ce3c680273c626072bbe1c84a90ca5221d"
STUDY = "f62186d0a175b9ab81573d7d9eb06ddc4b8144b57b9a93aec0aacc6959ba7e6f"


def cases(root, subset):
    if subset == "speech":
        groups, pcm = edge.load(root / "himia-hardneg-20260928")
        edges = [edge.excerpts(groups[s], pcm) for s in sorted(groups)]
        del pcm
        if len(edges) != 15 or len({right for _, right in edges}) != 15:
            raise ValueError("Unexpected speech coverage")
        clips = [c for c in edge.cross.sources(root) if c[0] in (9, 56, 128)]
        for i, k, phase, start, stop, quiet, speech in transfer.batches(clips, edges, 0):
            for j, wave in enumerate([quiet, *speech]):
                yield str(i), (phase, j-1), k, start, stop, wave
    elif subset == "erased":
        for name, j, _, pcm in pair.shortened(root):
            yield name, j, 0, 0, len(pcm)//2, pcm
    else:
        for i, (group, _, label, pcm, verdict) in enumerate(edge.cross.reviewed(root)):
            if label or (group != "near-words" and verdict != "accepted"):
                continue
            for ms in range(0, 30, 2):
                yield str(i), ms, 0, 0, len(pcm)//2, bytes(ms*32)+pcm+bytes(16000)


def probe(exe, row, offset, pcm):
    _, proc = early.adapt.run(exe, pcm, "--primary-offset-live", row + struct.pack("<f", offset),
                              expected_model=early.pack.PACK)
    if early.clock.pending.identity(proc) != (early.pack.PACK, early.fit.s.t.PACK):
        raise ValueError("Unexpected study identity")
    lines = proc.stderr.splitlines()
    counts, = [line.split()[1:] for line in lines if line.startswith(b"TEMPO_COUNTS ")]
    n = (len(pcm)//2-720)//480+1
    if list(map(int, counts)) != [n]*3 or f"PRIMARY_OFFSET {offset}".encode() not in lines:
        raise ValueError("Unexpected offset or frame count")
    ids, ends = early.clock.field.observed_delivery(proc, len(pcm)//2, "block")
    return proc.stdout, list(zip(ids, ends)), early.trace(proc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "study", "baseline", "guard"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--subset", choices=("speech", "negative", "erased"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    row = early.adapt.verified(args.guard, rows.PHASE_GUARD)
    early.adapt.verified(args.baseline, BASE)
    early.adapt.verified(args.study, STUDY)
    jobs = list(cases(args.root, args.subset))
    offsets = (1, 2, 4, 6)
    report = dict(planned=len(jobs), subset=args.subset, dry_run=args.dry_run, offsets=offsets,
                  inputs=sha256(b"".join(sha256(j[-1]).digest() for j in jobs)).hexdigest())
    if len(jobs) != {"speech": 720, "negative": 630, "erased": 960}[args.subset]:
        raise ValueError("Unexpected input coverage")

    def check(job):
        i, key, k, start, stop, pcm = job
        base, events = early.clock.audit.replay(args.baseline, rows.identity(rows.PHASE_GUARD), pcm)
        reference = base.stdout, events, early.trace(base)
        if probe(args.study, row, 0, pcm) != reference:
            raise ValueError("Study changed zero-offset control")
        def classify(result):
            return edge.classify(k, start, stop, result[1], result[2])
        return i, key, classify(reference), [classify(probe(args.study, row, v, pcm)) for v in offsets]

    if not args.dry_run:
        totals = defaultdict(Counter)
        changed = defaultdict(Counter)
        with ThreadPoolExecutor(4) as pool:
            for i, key, control, results in pool.map(check, jobs):
                name = i if args.subset != "negative" else "negative"
                totals[name+"/0"][control] += 1
                for v, state in zip(offsets, results):
                    totals[f"{name}/{v}"][state] += 1
                    if state != control:
                        changed[f"{i}/{v}"][control+"/"+state] += 1
        early.adapt.verified(args.baseline, BASE)
        early.adapt.verified(args.study, STUDY)
        report.update(totals=totals, changed=changed)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
