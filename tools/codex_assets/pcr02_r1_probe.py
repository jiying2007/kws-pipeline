"""Noncommercial offline research. Hold out whole synthetic voices, never export weights."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_arm_replay import identity
    from .pcr02_r1_paths import frames, parse_replay, reviewed
    from .pcr02_r1_tempo import RATES, transform
else:
    from pcr02_arm_replay import identity
    from pcr02_r1_paths import frames, parse_replay, reviewed
    from pcr02_r1_tempo import RATES, transform


def sources(root):
    by_pcm = {}
    for folder in ("qwen3-train", "qwen3-holdout", "qwen-competitor-pilot"):
        path = root / "software-closure-20260928" / folder / "manifest.jsonl"
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["text"] in ("你好小窝", "你好小吴"):
                key = row["pcm_sha256"]
                if key in by_pcm:
                    raise ValueError("Repeated source")
                by_pcm[key] = (row["speaker_id"], int(row["text"] == "你好小窝"))
    cases = {}
    excluded = []
    for i, (_, _, label, pcm, review) in enumerate(reviewed(root)):
        key = sha256(pcm).hexdigest()
        if key not in by_pcm:
            continue
        voice, expected = by_pcm.pop(key)
        if label != expected:
            raise ValueError("Label mismatch")
        if review == "accepted":
            cases[i] = (voice, label, pcm)
        else:
            excluded.append(i)
    counts = Counter((voice, label) for voice, label, _ in cases.values())
    if by_pcm or counts != {("Vivian", 1): 2, ("Dylan", 1): 2, ("Serena", 1): 1,
                            ("Vivian", 0): 1, ("Dylan", 0): 1}:
        raise ValueError("Unexpected reviewed voice coverage")
    return cases, excluded


def unit(vector):
    norm = math.hypot(*vector)
    if len(vector) != 140 or not math.isfinite(norm) or not norm:
        raise ValueError("Invalid hidden state")
    return tuple(x / norm for x in vector)


def feature(result, pcm):
    ids = parse_replay(result, pcm)
    rows = frames(result.stderr, len(pcm)//2)
    vectors = [line.split()[1:] for line in result.stderr.splitlines()
               if line == b"R1_FEATURE" or line.startswith(b"R1_FEATURE ")]
    wu = [line.split()[1:] for line in result.stderr.splitlines() if line.startswith(b"R1_WU ")]
    if len(vectors) != len(rows) or len(wu) != len(rows):
        raise ValueError("Incomplete diagnostic trace")
    if not ids:
        return None
    if ids != [1]:
        raise ValueError("Unexpected multiple or non-K1 event")
    end = json.loads(result.stdout)["end_sample"]
    j, rem = divmod(end - 720, 480)
    if rem or not 0 <= j < len(rows) or max(rows[j], key=rows[j].get) != 2093:
        raise ValueError("K1 event is not aligned to WO")
    rivals = tuple(map(float, wu[j]))
    if len(rivals) != 3 or not all(map(math.isfinite, rivals)):
        raise ValueError("Invalid competitor scores")
    return rows[j][2093] - max(rivals), unit(tuple(map(float, vectors[j])))


def mean(vectors):
    if not vectors or any(len(v) != 140 for v in vectors):
        raise ValueError("Invalid centroid inputs")
    return tuple(math.fsum(xs) / len(vectors) for xs in zip(*vectors))


def evaluate(hits, cases, train, test):
    if not train or not test or train & test:
        raise ValueError("Require disjoint voice sets")
    centroids = defaultdict(list)
    train_pos = []
    train_neg = []
    held = {0: [], 1: []}
    for i, (voice, label, _) in cases.items():
        if voice in train:
            if not hits[i]:
                raise ValueError("No training proposals for a source")
            centroids[label].append(mean([x for _, x in hits[i]]))
            (train_pos if label else train_neg).extend(hits[i])
        elif voice in test:
            held[label].extend(hits[i])
    if not centroids[0] or not train_pos or not held[1]:
        raise ValueError("Insufficient class coverage")
    direction = unit(tuple(p-n for p, n in zip(mean(centroids[1]), mean(centroids[0]))))

    def projection(item):
        if len(item[1]) != len(direction):
            raise ValueError("Invalid projection input")
        return math.fsum(a*b for a, b in zip(item[1], direction))

    report = dict(train=sorted(train), test=sorted(test), positive=len(held[1]), negative=len(held[0]),
                  train_positive=len(train_pos), train_negative=len(train_neg))
    for key, score in (("margin", lambda x: x[0]), ("projection", projection)):
        threshold = min(map(score, train_pos))
        report[key] = dict(threshold=threshold,
                           train_removed=sum(score(row) < threshold for row in train_neg),
                           lost=sum(score(row) < threshold for row in held[1]),
                           removed=sum(score(row) < threshold for row in held[0]))
    return report


def sweep(hits, cases):
    """Exploratory ablation only. Never tune the voice folds with these rows."""
    rows = {}
    for limit in (1, 2, 3, 4):
        rows[limit] = {i: sum(gap <= limit for gap, _ in hits[i]) for i in cases}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "replay", "ffmpeg", "baseline"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    programs = [p.resolve(strict=True) for p in (args.replay, args.ffmpeg, args.baseline)]
    cases, excluded = sources(args.root)
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in programs]
    report = dict(binaries=hashes(), excluded=excluded, inference=not args.dry_run,
                  sources={i: [v, k, sha256(p).hexdigest()] for i, (v, k, p) in cases.items()},
                  trials=len(cases)*len(RATES)*30)
    if report["binaries"][0] == report["binaries"][2]:
        parser.error("Expected distinct tracing and baseline replays")
    if args.dry_run:
        print(json.dumps(report))
        return
    hits = defaultdict(list)
    digest = sha256()
    def probe(job):
        i, pcm = job
        run = subprocess.run([programs[0]], input=pcm, capture_output=True, check=True, timeout=90)
        ref = subprocess.run([programs[2]], input=pcm, capture_output=True, check=True, timeout=90)
        parse_replay(ref, pcm)
        if identity(run) != identity(ref) or run.stdout != ref.stdout:
            raise ValueError("Trace and baseline differ")
        return i, identity(run), feature(run, pcm), sha256(pcm).digest()
    with ThreadPoolExecutor(3) as pool:
        for rate in RATES:
            batch = [(i, transform(pcm, rate, programs[1])) for i, (_, _, pcm) in cases.items()]
            jobs = [(i, bytes(offset*32)+data+bytes(8960)) for i, data in batch for offset in range(30)]
            for i, ids, row, key in pool.map(probe, jobs):
                if report.setdefault("identity", ids) != ids:
                    raise ValueError("Model changed")
                digest.update(key)
                if row is not None:
                    hits[i].append(row)
    if hashes() != report["binaries"]:
        raise ValueError("Binary changed")
    voices = {"Dylan", "Vivian"}
    report.update(digest=digest.hexdigest(), hits={i: len(hits[i]) for i in cases}, sweep=sweep(hits, cases),
                  folds=[evaluate(hits, cases, voices-{v}, {v}) for v in sorted(voices)],
                  control=evaluate(hits, cases, voices, {"Serena"}))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
