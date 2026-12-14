"""Inject one pre-commit loss at five interior positions in each Qwen20 positive."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_r1_stream import datasets, development_clips
else:
    from pcr02_r1_stream import datasets, development_clips


POLICIES = ("seq_only", "guarded", "padded")


def outcomes(program, pcm, pos):
    result = subprocess.run([program.resolve(), "--drop", str(pos)], input=pcm,
                            capture_output=True, timeout=30, check=True)
    stats = dict(f.split("=") for f in result.stdout.decode().split())
    if (int(stats["frames"]) * 1280 != len(pcm)
            or int(stats["lost"]) != bool(pos) or int(stats["gaps"]) != bool(pos)):
        raise ValueError("Gap injection failed")
    rows = [tuple(map(int, stats[k].split(","))) for k in POLICIES]
    if any(len(row) != 2 or min(row) < 0 for row in rows):
        raise ValueError("Invalid event counts")
    return rows


def stress_cases(root):
    clips = development_clips(root)
    negatives = []
    for label, pcm in clips:
        # Only round up the last partial block; never extend score windows
        # by silently adding a full block to an already aligned clip.
        data = pcm + bytes(-len(pcm) % 1280)
        n = len(data) // 1280
        positions = [5 + (n - 6) * i // 4 for i in range(5)]
        if n < 10 or len(set(positions)) != 5:
            raise ValueError("Insufficient injection positions")
        yield ("positive" if label else "negative"), label, data, positions
        if not label:
            negatives.append(data)
    # Keep a separate diagnostic for pairs which may sound like a command
    # across the join. Drop the last left or first right block.
    for left, right in zip(negatives, negatives[1:] + negatives[:1]):
        boundary = len(left) // 1280
        yield "join", 0, left + right, [boundary, boundary + 1]


def score_stress(program, cases):
    def trial(case):
        group, label, pcm, positions = case
        expected = (int(label == 1), int(label == 2))
        control = outcomes(program, pcm, 0)
        if len(set(control)) != 1:
            raise ValueError("Intact controls differ")
        row = Counter(controls=1, intact_correct=int(control[0] == expected))
        for pos in positions:
            observed = outcomes(program, pcm, pos)
            row["injected"] += 1
            for name, ids in zip(POLICIES, observed):
                row[name + "_correct"] += int(ids == expected)
                row[name + "_wrong_or_multiple"] += int(ids != expected and any(ids))
            row["padded_gain"] += int(observed[2] == expected and observed[0] != expected)
            row["padded_loss"] += int(observed[2] != expected and observed[0] == expected)
        return group, row

    summary = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for group, row in pool.map(trial, cases):
            summary.setdefault(group, Counter()).update(row)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pool", "replay", "root"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stress", action="store_true",
                        help="Check 130 clips and 60 joined negative pairs")
    args = parser.parse_args()
    if args.stress:
        cases = list(stress_cases(args.root))
        if args.dry_run:
            print(len(cases), "controls", sum(len(c[-1]) for c in cases), "injections")
        else:
            print(json.dumps(score_stress(args.pool, cases)))
        return
    clips = next(datasets(args.root))[1][:20]
    if len(clips) != 20 or any(len(p) % 1280 for _, p in clips):
        raise ValueError("Expected complete Qwen20 blocks")
    if args.dry_run:
        print("20 controls and 50 injected gaps")
        return

    def trial(item):
        index, (label, pcm) = item
        ref = subprocess.run([args.replay.resolve()], input=pcm, capture_output=True,
                             timeout=30, check=True)
        ids = [json.loads(line)["keyword_id"] for line in ref.stdout.splitlines()]
        bounds = [list(map(int, line.split()[1:])) for line in ref.stderr.splitlines()
                  if line.startswith(b"R1_BOUNDS ")]
        if ids != ([label] if label else []) or len(bounds) != len(ids):
            raise ValueError(f"Unexpected TRACE control at {index}")
        positions = [0]
        if label:
            word, first, last = bounds[0]
            # Convert model input dependency to 1-based 40 ms block numbers.
            lo, hi = [(719 + 480 * frame) // 640 + 1 for frame in (first, last)]
            if word != label or hi - lo < 6:
                raise ValueError("Insufficient interior blocks")
            positions += [lo + (hi - lo) * i // 6 for i in range(1, 6)]
        counts = Counter()
        for pos in positions:
            for field, hits in zip(POLICIES, outcomes(args.pool, pcm, pos)):
                if not pos and hits != (ids.count(1), ids.count(2)):
                    raise ValueError("Control changed")
                if pos:
                    counts[field + "_events"] += sum(hits)
                    counts[field + "_correct"] += int(hits == (ids.count(1), ids.count(2)))
        return counts

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(trial, enumerate(clips)))
    totals = Counter()
    for row in rows:
        totals.update(row)
    print(json.dumps(dict(controls=len(rows), injected=50, **totals)))


if __name__ == "__main__":
    main()
