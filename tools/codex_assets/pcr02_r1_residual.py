"""Cross-check tail misses and test K2 endings on synthetic joins, never field labels."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path

if __package__:
    from .pcr02_r1_duplicate import reviewed, frames, greedy, WORDS, replay, parse_replay
    from .pcr02_r1_tail import decode
else:
    from pcr02_r1_duplicate import reviewed, frames, greedy, WORDS, replay, parse_replay
    from pcr02_r1_tail import decode


def inspect(exe, pcm):
    result = replay(exe, pcm)
    ids = parse_replay(result, pcm)
    rows = frames(result.stderr, len(pcm)//2)
    rivals = [tuple(map(float, line.split()[1:])) for line in result.stderr.splitlines()
              if line.startswith(b"R1_WU ")]
    if len(rivals) != len(rows) or any(len(r) != 3 or not all(map(math.isfinite, r)) for r in rivals):
        raise ValueError("Expected R1_WU for every frame")
    veto = Counter()
    for line in result.stdout.splitlines():
        event = json.loads(line)
        if event["keyword_id"] == 2:
            idx, rem = divmod(event["end_sample"] - 720, 480)
            if rem or not 0 <= idx < len(rows):
                raise ValueError("Incorrect model frame")
            row = rows[idx]
            veto["veto"] += any(k in row and row[2093] - row[k] <= 4 for k in (1164, 1479))
            noon, _, house = rivals[idx]
            veto["both1"] += row[2093] - min(noon, house) <= 1
    return ids, rows, greedy(rows), veto


def shadow(rows, peaks):
    """An exact K2 prefix followed by a close rival. No cooldown simulation."""
    for i in range(3, len(peaks)):
        path = peaks[i-3:i+1]
        if tuple(t for _, t in path[:3]) != WORDS[2][:3]:
            continue
        end, token = path[-1]
        if token == 2093 or end - path[0][0] > 40 or path[2][0] - path[1][0] > 20:
            continue
        if rows[end][2093] > rows[end][0] and rows[end][token] - rows[end][2093] <= 1:
            return token
    return None


def summarize(exe, pcm, label, offset):
    ids, rows, peaks, veto = inspect(exe, bytes(32 * offset) + pcm + bytes(8960))
    rival = shadow(rows, peaks) if not ids else None
    return Counter(hit=int(ids == [label]), wrong_multiple=int(bool(ids) and ids != [label]),
                   shadow=int(rival is not None), house=int(rival == 1479), **veto)


def residual(exe, cases, pool):
    negatives = [p for _, _, label, p, _ in cases if not label and len(p) >= 32000]
    positives = [(i, row) for i, row in enumerate(cases) if row[2]]

    def probe(entry):
        i, (name, index, label, pcm, review) = entry
        ids, rows, peaks, _ = inspect(exe, pcm + bytes(8960))
        if ids == [label]:
            return None
        speech = negatives[i % len(negatives)]
        follow = [decode(exe, pcm + suffix) for suffix in
                  (speech[:8960], bytes(2560) + speech[:6400])]
        return dict(group=name, index=index, label=label, review=review,
                    peaks=peaks, speech=follow[0], gap80=follow[1])

    for pos, detail in enumerate(pool.map(probe, positives)):
        if detail is None:
            continue
        _, (_, _, label, pcm, _) = positives[pos]
        def phase(offset):
            return summarize(exe, pcm, label, offset)
        counts = Counter()
        for value in pool.map(phase, range(30)):
            counts.update(value)
        print(json.dumps(dict(probe=pos, phases=counts, **detail)), flush=True)


def join_cases(exe, cases):
    source = {(name, i): (label, pcm, review) for name, i, label, pcm, review in cases}

    def half(group, i, expected, left):
        label, pcm, verdict = source[group, i]
        if verdict != "accepted" or label != expected:
            raise ValueError("Unexpected source")
        _, _, peaks, _ = inspect(exe, pcm + bytes(8960))
        if len(peaks) != 4 or peaks[2][1] != 1462:
            raise ValueError("Unexpected anchor sequence")
        cut = 45 + 15 * (peaks[1][0] + peaks[2][0]) - 180
        if not 60 < cut < len(pcm)//32 - 60:
            raise ValueError("Invalid cut")
        if left:
            return pcm[:32*cut]
        return [pcm[32*(cut+delta):] for delta in (-60, 0, 60)]

    prefixes = [half("development64", i, 2, True) for i in (0, 4)]
    for name, label, indices in (("development64", 1, (3, 20)), ("near-words", 0, (1, 5))):
        for index in indices:
            endings = half(name, index, label, False)
            jobs = [(p+s, offset) for p in prefixes for s in endings for offset in range(30)]
            yield name, index, jobs


def joins(exe, cases, pool):
    def run(job):
        return summarize(exe, job[0], 2, job[1])
    for name, index, jobs in join_cases(exe, cases):
        counts = Counter()
        for value in pool.map(run, jobs):
            counts.update(value)
        print(json.dumps(dict(source=name, index=index, trials=len(jobs),
                              k2=counts["hit"], **{k:v for k,v in counts.items() if k != "hit"})),
              flush=True)


def k2_phases(exe, cases, pool):
    def run(job):
        i, pcm, offset = job
        return i, summarize(exe, pcm, 2, offset)
    counts = {}
    jobs = ((i, p, offset) for i, (_, _, label, p, _) in enumerate(cases)
            if label == 2 for offset in range(30))
    for i, row in pool.map(run, jobs):
        counts.setdefault(i, Counter()).update(row)
    if len(counts) != 35:
        raise ValueError("Expected 35 K2 recordings")
    print(json.dumps(dict(total=sum(counts.values(), Counter()),
                          affected={k:v for k,v in counts.items() if v["veto"] or v["shadow"] or v["both1"]})))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--joins", action="store_true")
    mode.add_argument("--k2", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cases = list(reviewed(args.root))
    if len(cases) != 130 or sum(bool(c[2]) for c in cases) != 70:
        parser.error("Unexpected input set")
    exe = args.replay.resolve()
    digest = sha256(exe.read_bytes()).hexdigest()
    print(json.dumps(dict(binary=digest, joins=args.joins, k2=args.k2, clips=len(cases))), flush=True)
    if args.dry_run:
        return
    with ThreadPoolExecutor(4) as pool:
        operation = joins if args.joins else k2_phases if args.k2 else residual
        operation(exe, cases, pool)
    if digest != sha256(exe.read_bytes()).hexdigest():
        raise ValueError("Replay changed")


if __name__ == "__main__":
    main()
