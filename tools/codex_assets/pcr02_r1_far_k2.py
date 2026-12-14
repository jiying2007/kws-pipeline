"""Pair K2 room ablations at the original long-stream insertion points."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .pcr02_pending_native import bounds, delivery, hits
    from .pcr02_r1_longpair import assemble, load, negatives, plans
    from .pcr02_r1_motor import prepare
    from .pcr02_r1_paths import frames, greedy, reviewed
else:
    from pcr02_pending_native import bounds, delivery, hits
    from pcr02_r1_longpair import assemble, load, negatives, plans
    from pcr02_r1_motor import prepare
    from pcr02_r1_paths import frames, greedy, reviewed

FAR = "73a97b099025dcd47dd45b908fe352f3f3903a9e97cd8ba0dd2da637d9e0485d"
X, W = 1462, 2093


def wo_evidence(row):
    """Measure the actual decision frame separately from the interval optimum."""
    other, = (k for k in row if k not in (0, 1027, 1401, X, W))
    return dict(xiao_gap=row[X]-row[W], blank_lead=row[W]-row[0],
                rival=other, rival_lead=row[W]-row[other])


def trace(rows, start, stop):
    # Collapse before cropping so a token spanning the left edge is not a new onset.
    peaks = [(j, k) for j, k in greedy(rows) if start < 720+480*j <= stop+4800]
    shape = "".join({X: "X", W: "W"}.get(k, "-") for _, k in peaks)
    result = dict(shape=shape, peaks=peaks)
    if shape == "XWW":
        first, last = peaks[1][0], peaks[2][0]
        # Only consider frames between WO onsets, under existing timing limits.
        eligible = [max(rows[j].values())-rows[j][X] for j in range(first+1, last)
                    if 6 <= j-first <= 16 and 3 <= last-j <= 5
                    and rows[j][0] == max(rows[j].values())]
        result["best_blank_gap"] = min(eligible, default=None)
    elif shape == "XXXW":
        # Search for a weak first WO without assuming the middle X is its location.
        first, third = peaks[0][0], peaks[2][0]
        eligible = [max(rows[j].values())-rows[j][W] for j in range(first+1, third)
                    if 4 <= j-first <= 10]
        result["first_wo_gap"] = min(eligible, default=None)
        result["middle_xiao"] = wo_evidence(rows[peaks[1][0]])
        result["final_wo"] = wo_evidence(rows[peaks[3][0]])
    return result


def crop(data, start, stop, replacement):
    left = start//1920*1920 - 96000
    right = stop+16000
    if left < 0 or right*2 > len(data) or len(replacement) != (stop-start)*2:
        raise ValueError("Unmatched target window")
    return data[left*2:start*2]+replacement+data[stop*2:right*2], (2, start-left, stop-left)


def summarize(records):
    totals = {}
    for case in records:
        conditions = case["conditions"]
        far = conditions["room_motor"]
        for key in (case["verdict"], str(case["source"]), "all"):
            row = totals.setdefault(key, Counter())
            row["windows"] += 1
            for mode, outcome in conditions.items():
                row[mode] += int(outcome["hit"])
            for mode in ("direct_motor", "room"):
                if conditions[mode]["hit"] != far["hit"]:
                    row[mode + ("_to_far_gained" if far["hit"] else "_to_far_lost")] += 1
            if not far["hit"]:
                row["miss_" + far["shape"]] += 1
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "replay", "trace"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    def binaries():
        return [sha256(p.read_bytes()).hexdigest() for p in (args.replay, args.trace)]
    hashes = binaries()
    if hashes[0] == hashes[1]:
        parser.error("Need separate TRACE and PEAK_TRACE builds")
    clean, scenes = load(args.root)
    probes, meta = plans(clean, scenes["far_motor"])
    data, targets = assemble(negatives(args.root), probes["far"])
    if sha256(data).hexdigest() != FAR or len(targets) != 150:
        raise ValueError("Changed far stream")
    verdict = {pcm: v for _, _, word, pcm, v in reviewed(args.root) if word == 2}
    _, cases = prepare(args.root, 0)
    variants = {i: group for i, _, word, group in cases if word == 2}
    reviews = {i: verdict[pcm] for i, (word, pcm) in enumerate(clean.values()) if word == 2}
    if set(variants) != set(reviews) or set(reviews.values()) - {"accepted", "rejected"}:
        raise ValueError("Unreviewed K2 source")

    def probe(i):
        word, start, stop = targets[i]
        source = meta[i][1]
        controls = dict(variants[source], clean=probes["clean"][i][1])
        if word != 2 or controls["room_motor"] != data[start*2:stop*2]:
            raise ValueError("Room insertion mismatch")
        summary = {}
        for name, pcm in controls.items():
            audio, target = crop(data, start, stop, pcm)
            if args.dry_run:
                continue
            result, events = delivery(args.trace, audio)
            onsets = bounds(result, [w for w, _ in events])
            if name == "room_motor":
                reference, expected = delivery(args.replay, audio)
                if events != expected or onsets != bounds(reference, [w for w, _ in expected]):
                    raise ValueError("Trace changes observed events")
            summary[name] = dict(hit=bool(hits(onsets, [target])),
                                 **trace(frames(result.stderr, len(audio)//2), *target[1:]))
        return dict(index=i, source=source, verdict=reviews[source], conditions=summary)

    with ThreadPoolExecutor(4) as pool:
        records = list(pool.map(probe, [i for i, (w, _) in enumerate(meta) if w == 2]))
    if hashes != binaries() or len(records) != 75:
        raise ValueError("Changed executable or missing target")
    summary = {} if args.dry_run else summarize(records)
    print(json.dumps(dict(binaries=hashes, pcm=FAR, reviews=reviews, dry_run=args.dry_run, summary=summary,
                          records=records), sort_keys=True))


if __name__ == "__main__":
    main()
