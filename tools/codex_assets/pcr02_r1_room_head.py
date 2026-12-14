"""Noncommercial K1 terminal-feature study. Never export features or fitted weights."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path

if __package__:
    from .pcr02_r1_room_pack import render, sources, seeds
    from .pcr02_r1_probe import feature
    from .pcr02_r1_room_veto import a, bounds, FOLDED, PACK, identity
else:
    from pcr02_r1_room_pack import render, sources, seeds
    from pcr02_r1_probe import feature
    from pcr02_r1_room_veto import a, bounds, FOLDED, PACK, identity

PLANS = ("13a39ab7a79a5f0824f1538eacbe8da900d1ca9de851632246b78381c7888552",
         "5e472184791aacf825ebd86d6318edadeb426b7f1fbd6f68c3e12dcc9903f5bb")


def dot(w, x):
    if len(w) != 140 or len(x) != 140:
        raise ValueError("Expected 140 terminal features")
    return math.fsum(a*b for a, b in zip(w, x))


def fit(samples):
    """Weighted logistic regression on unit vectors. Each class and source has equal say."""
    by_class = {label: Counter(i for i, y, _, _ in samples if y == label) for label in (0, 1)}
    if not all(by_class.values()) or by_class[0].keys() & by_class[1].keys():
        raise ValueError("Missing class or conflicting source labels")
    examples = [(x, y, 0.5/len(by_class[y])/by_class[y][i]) for i, y, _, x in samples]
    w = [0.0]*140
    bias = 0.0
    for _ in range(300):
        errors = [(1/(1+math.exp(-dot(w, x)-bias))-y)*weight for x, y, weight in examples]
        bias -= math.fsum(errors)
        w = [0.99*v-math.fsum(e*row[0][j] for e, row in zip(errors, examples))
             for j, v in enumerate(w)]
    return w


def evaluate(records, train, test, *, same_voices=False):
    valid_split = train == test if same_voices else train.isdisjoint(test)
    if not train or not test or not valid_split:
        raise ValueError("Require identical voices for room control or disjoint voices for transfer")
    # Rows contain only baseline proposals. HUA_GAP may have removed some.
    samples = [(i, label, margin, x) for fresh, voice, i, label, margin, x, _ in records
               if not fresh and voice in train]
    target = [(label, margin, x, keep) for fresh, voice, _, label, margin, x, keep in records
              if fresh and voice in test]
    if not any(label for label, _, _, _ in target):
        raise ValueError("No held positive events")
    w = fit(samples)
    result = dict(train=sorted(train), test=sorted(test), same_voices=same_voices, train_hits=len(samples),
                  train_negative=sum(not row[1] for row in samples))
    for name, score in (("wu_margin", lambda m, x: m), ("logistic", lambda m, x: dot(w, x))):
        threshold = min(score(m, x) for _, label, m, x in samples if label)
        counts = Counter()
        for label, margin, x, keep in target:
            key = "positive" if label else "negative"
            counts[key] += 1
            counts[key+"_kept"] += int(keep)
            counts[key+"_blocked"] += int(score(margin, x) < threshold)
            counts[key+"_extra"] += int(keep and score(margin, x) < threshold)
        result[name] = dict(counts, train_blocked=sum(score(m, x) < threshold
                            for _, label, m, x in samples if not label))
    return result


def observe(job):
    paths, fresh, seed, voice, i, label, pcm = job
    _, clips = render((seed, label, pcm))
    events, keys = [], []
    for data in clips:
        keys.append((sha256(data).hexdigest(), len(data)//2))
        rows = []
        for path in paths:
            ids, proc = a.run(path, data, expected_model=FOLDED)
            if identity(proc) != (FOLDED, PACK):
                raise ValueError("Unexpected model or pack")
            rows.append((bounds(proc, ids), feature(proc, data)))
        if rows[1][0] and rows[1] != rows[0]:
            raise ValueError("Changed peaks or features")
        if rows[0][0]:
            margin, x = rows[0][1]
            events.append((fresh, voice, i, label, margin, x, bool(rows[1][0])))
    return fresh, keys, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "candidate"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    paths = (args.baseline.resolve(), args.candidate.resolve())
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in paths]
    initial = hashes()
    if initial[0] == initial[1]:
        parser.error("Use distinct trace builds")
    cases, _ = sources(args.root)
    jobs = [(paths, j >= 2, s, v, i, y, p) for j, s in enumerate(seeds(cases))
            for i, (v, y, p) in sorted(cases.items())]
    report = dict(binaries=initial, dry_run=args.dry_run, trials=len(jobs)*12)
    if not args.dry_run:
        if __package__:
            from .pcr02_field_pair import delivery_identity
        else:
            from pcr02_field_pair import delivery_identity
        records = []
        groups = defaultdict(list)
        with ProcessPoolExecutor(4) as pool:
            for fresh, keys, events in pool.map(observe, jobs):
                groups[fresh].extend(keys)
                records.extend(events)
        for fresh in (False, True):
            plan = "".join(json.dumps(delivery_identity(k, n), sort_keys=True)+"\n"
                           for k, n in sorted(groups[fresh]))
            if sha256(plan.encode()).hexdigest() != PLANS[fresh]:
                raise ValueError("Changed matched-room inputs")
        if hashes() != initial:
            raise ValueError("Replay changed")
        voices = {"Dylan", "Vivian"}
        report.update(folds=[evaluate(records, voices-{v}, {v}) for v in sorted(voices)],
                      room_control=evaluate(records, voices, voices, same_voices=True),
                      control=evaluate(records, voices, {"Serena"}))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
