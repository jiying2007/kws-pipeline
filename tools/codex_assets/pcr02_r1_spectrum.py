"""Paired noise substitution on R1 voice study's white-noise room seeds."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .pcr02_r1_voice import TEST, a, render, schedule, sources
else:
    from pcr02_r1_voice import TEST, a, render, schedule, sources


def controls(job):
    pcm, seed, scene = job
    if scene != TEST["white"]:
        raise ValueError("Expected white reference")
    return {name: render((pcm, seed, scene[:-1] + (name,))) for name in TEST}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    train, test, _ = sources(args.root)
    jobs = [(test[i][1], job) for replica in (0, 1)
            for (i, name, _), job in schedule(train, test, replica)[1].items() if name == "white"]
    binary = sha256(args.baseline.read_bytes()).hexdigest()
    result = dict(binary=binary, rooms=len(jobs), dry_run=args.dry_run)
    if not args.dry_run:
        with ProcessPoolExecutor(max_workers=4) as pool:
            cases = list(pool.map(controls, [job for _, job in jobs]))
        result["pcm"] = {name: sha256(b"".join(sha256(c[name]).digest() for c in cases)).hexdigest()
                         for name in TEST}
        totals = defaultdict(Counter)
        def evaluate(item):
            label, case, ms = item
            events = {name: a.run(args.baseline, a.padded(pcm, ms))[0] for name, pcm in case.items()}
            return {f"{name}/{label}": a.compare(label, events["white"], value)
                    for name, value in events.items()}
        inputs = ((label, case, ms) for (label, _), case in zip(jobs, cases) for ms in (0, 10, 20))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for rows in pool.map(evaluate, inputs):
                for key, counts in rows.items():
                    totals[key].update(counts)
        result["paired"] = totals
    if sha256(args.baseline.read_bytes()).hexdigest() != binary:
        raise ValueError("Baseline changed")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
