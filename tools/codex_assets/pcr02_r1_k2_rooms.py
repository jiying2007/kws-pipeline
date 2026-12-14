"""Evaluate paired K2 decoders on unseen renderings and additional source PCM."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_matched_rooms as rooms, pcr02_r1_secondary as s
    from .pcr02_r1_paths import greedy
else:
    import pcr02_r1_matched_rooms as rooms
    import pcr02_r1_secondary as s
    from pcr02_r1_paths import greedy


def select(clean, reviewed, train, dual=False):
    rows = list(reviewed)
    extra = list(s.split(s.t.sources(clean, rows), train))
    known = {p for w, p in clean.values() if dual or w == 2}
    if known.intersection(p for _, _, _, p in train):
        raise ValueError("Scene source used in residual training")
    selected = {}
    for g, i, w, p, verdict in rows:
        if p in known and verdict == "accepted":
            selected[g, i] = ("scene" + str(w) if dual else "scene", w, p)
    for g, i, w, p, verdict in extra:
        if verdict == "accepted" and (dual or w in (0, 2)):
            selected[g, i] = ("extra" + str(w) if dual else ("extra" if w else "negative"), w, p)
    if len({p for _, _, p in selected.values()}) != len(selected):
        raise ValueError("Duplicate evaluation audio")
    return selected


def transfer_seeds(previous):
    result = [int.from_bytes(sha256(b"k2-transfer-v1" + bytes([i])).digest()[:4], "big")
              for i in range(1, 16)]
    if len(set(result)) != len(result) or set(result).intersection(previous):
        raise ValueError("Transfer seeds overlap")
    return result


def shape(rows):
    return "".join({1462: "X", 2093: "W"}.get(k, "-") for _, k in greedy(rows)) or "empty"


def evaluate(job, *, candidate_model=s.t.FOLDED):
    paths, seed, shift, key, case, diagnose = job
    group, label, source = case
    pcm = s.v.render((source, seed, s.v.FIXED))
    stats = defaultdict(Counter)
    changed = []
    details = Counter()
    for ms, extra in rooms.offsets(shift):
        clip = bytes(2*extra) + s.a.padded(pcm, ms)
        pair = []
        for path, model in zip(paths, (s.t.FOLDED, candidate_model)):
            ids, proc = s.a.run(path, clip, expected_model=model)
            if s.t.identity(proc) != (model, s.t.PACK):
                raise ValueError("Replay identity mismatch")
            pair.append(s.t.bounds(proc, ids))
        mode = "shifted" if extra else "grid"
        if diagnose:
            rows = rooms.frames(proc.stderr, len(clip)//2)
            if pair[0] != pair[1]:
                raise ValueError("Trace decoder changed event boundaries")
            if label == 2 and [w for w, _, _ in pair[0]] != [2]:
                details[group, key, shape(rows)] += 1
            elif not label:
                for word, _, _ in pair[0]:
                    details[group, key, str(word)] += 1
        stats[group + "/" + mode].update(s.t.metrics(label, *pair))
        if pair[0] != pair[1]:
            changed.append([key, seed, ms*16+extra, *pair])
    return sha256(pcm).digest(), stats, changed, details


def main():
    from functools import partial
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "candidate"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--late-fit", action="store_true",
                        help="Compare pinned reflected-room fit on both keywords and negatives")
    parser.add_argument("--dual", action="store_true",
                        help="Compare two varied decoders on both keywords and negatives")
    parser.add_argument("--transfer", action="store_true",
                        help="Use a second disjoint room-seed set on the same source PCM")
    parser.add_argument("--diagnose", action="store_true",
                        help="Use a PEAK_TRACE build of the same decoder as candidate")
    args = parser.parse_args()
    if args.late_fit and (args.transfer or args.diagnose or args.dual):
        parser.error("Late fit has a separate paired room schedule")
    dual = args.late_fit or args.dual
    paths = (args.baseline, args.candidate)
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in paths]
    binaries = hashes()
    if binaries[0] == binaries[1]:
        parser.error("Choose distinct decoders")
    cases = select(s.a.load(args.root)[0], s.a.reviewed(args.root), s.v.sources(args.root)[0],
                   dual=dual)
    groups = Counter(g for g, _, _ in cases.values())
    expected = ({"scene0": 8, "scene1": 2, "scene2": 4, "extra0": 8, "extra1": 7, "extra2": 12}
                if dual else {"scene": 4, "extra": 12, "negative": 8})
    if groups != expected:
        raise ValueError("Unexpected K2 source split")
    previous = rooms.seeds(rooms.sources(args.root)[0])
    seeds = rooms.phase_rooms(previous)
    if args.transfer and not dual:
        seeds = transfer_seeds(previous + seeds)
    worker = evaluate
    if dual:
        excluded = previous + seeds + transfer_seeds(previous + seeds)
        start = 932201 if args.transfer else 922201
        seeds = list(range(start, start+6))
        if set(excluded).intersection(seeds):
            raise ValueError("Room seed overlap")
    if args.late_fit:
        worker = partial(evaluate, candidate_model=s.LATE_FIT)
    jobs = [(paths, seed, shift, key, case, args.diagnose) for shift, seed in enumerate(seeds, 1)
            for key, case in sorted(cases.items())]
    result = dict(binaries=binaries, dry_run=args.dry_run, diagnose=args.diagnose,
                  sources=groups, seeds=seeds, transfer=args.transfer,
                  planned=len(jobs)*12)
    if args.late_fit:
        result["models"] = [s.t.FOLDED, s.LATE_FIT]
    if not args.dry_run:
        digest = sha256()
        stats, changes = defaultdict(Counter), []
        details = Counter()
        with ProcessPoolExecutor(4) as pool:
            for audio, counts, changed, counts_by_source in pool.map(worker, jobs):
                details.update(counts_by_source)
                digest.update(audio)
                for k, v in counts.items():
                    stats[k].update(v)
                changes.extend(changed)
        if binaries != hashes() or sum(c["total"] for c in stats.values()) != result["planned"]:
            raise ValueError("Binary drift or incomplete evaluation")
        result.update(render_sha256=digest.hexdigest(), totals=stats, changes=changes)
        if args.diagnose:
            if args.dual:
                shapes = Counter()
                for (group, _, pattern), n in details.items():
                    if group.endswith("2"):
                        shapes[pattern] += n
                result["k2_misses"] = shapes
            for group in groups:
                subset = [(k, key, n) for (g, key, k), n in details.items() if g == group]
                result[group] = [[key, k, n] for k, key, n in sorted(subset)]
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
