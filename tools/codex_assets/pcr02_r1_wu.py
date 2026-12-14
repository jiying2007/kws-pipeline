"""Host only. Measure additional WU vetoes on existing K1 proposals."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path

if __package__:
    from .pcr02_r1_paths import reviewed, frames, parse_replay
    from .pcr02_r1_duplicate import replay, phases
    from .pcr02_r1_gain import scale
else:
    from pcr02_r1_paths import reviewed, frames, parse_replay
    from pcr02_r1_duplicate import replay, phases
    from pcr02_r1_gain import scale


def margins(result, pcm):
    ids = parse_replay(result, pcm)
    rows = frames(result.stderr, len(pcm)//2)
    rivals = [list(map(float, line.split()[1:])) for line in result.stderr.splitlines()
              if line.startswith(b"R1_WU ")]
    if len(rows) != len(rivals) or any(len(row) != 3 or not all(map(math.isfinite, row))
                                       for row in rivals):
        raise ValueError("Missing or invalid WU scores")
    for word, line in zip(ids, result.stdout.splitlines()):
        if word != 1:
            continue
        frame, remainder = divmod(json.loads(line)["end_sample"] - 720, 480)
        if remainder or not 0 <= frame < len(rows):
            raise ValueError("Invalid frame")
        row = rows[frame]
        if min(row, key=lambda k: (-row[k], k)) != 2093:
            raise ValueError("Expected final WO")
        yield [row[2093] - value for value in rivals[frame]]


def flags(delta):
    noon, surname, house = delta
    return dict(any4=min(delta) <= 4, both4=max(noon, house) <= 4,
                both1=max(noon, house) <= 1, surname4=surname <= 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--near-gains", type=Path, metavar="CANDIDATE",
                        help="Compare actual decoders on level-shifted near-word negatives only")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    vocab = json.loads((args.root/"r1-input-3656b28/vocabulary.json").read_text())
    for token, index in zip("午吴屋窝", (1164, 1229, 1479, 2093)):
        if vocab["token_to_id"][token] != index:
            raise ValueError("Vocabulary mismatch")
    cases = [r for r in reviewed(args.root) if r[2] == 1 or r[0] == "near-words"]
    if len(cases) != 41:
        raise ValueError("Unexpected development inputs")
    binary = args.replay.resolve()
    digest = sha256(binary.read_bytes()).hexdigest()
    if args.near_gains:
        second = args.near_gains.resolve()
        candidate = sha256(second.read_bytes()).hexdigest()
        if candidate == digest:
            parser.error("Use distinct decoders")
        near = [r for r in cases if r[0] == "near-words"]
        if len(near) != 6 or any(row[2] for row in near):
            raise ValueError("Unexpected near-word controls")
        results = {}
        if not args.dry_run:
            for shift in (-2, -1, 0, 1):
                inputs, clips = [], 0
                for name, i, word, pcm, review in near:
                    audio, clipped = scale(pcm, shift)
                    clips += clipped
                    inputs.append((name, i, word, audio, review))
                results[shift] = dict(clipped_samples=clips, **phases(inputs, [binary, second]))
        if [digest, candidate] != [sha256(p.read_bytes()).hexdigest() for p in (binary, second)]:
            raise ValueError("Replay changed")
        print(json.dumps(dict(baseline=digest, candidate=candidate, shifts=results), sort_keys=True))
        return
    if args.dry_run:
        print(json.dumps(dict(cases=len(cases), binary=digest)))
        return

    def check(job):
        (name, i, word, audio, _), offset = job
        pcm = bytes(32*(600+offset)) + audio + bytes(8000)
        result = replay(binary, pcm)
        return name, i, word, offset, list(margins(result, pcm))

    counts = {"positive": Counter(), "negative": Counter()}
    details = []
    with ThreadPoolExecutor(4) as pool:
        jobs = ((case, i) for case in cases for i in range(30))
        for name, index, word, offset, events in pool.map(check, jobs):
            group = counts["positive" if word else "negative"]
            group.update(trials=1, proposals=len(events))
            for delta in events:
                group.update(flags(delta))
                if not word or flags(delta)["both1"]:
                    details.append([name, index, offset, [round(x, 4) for x in delta]])
    if digest != sha256(binary.read_bytes()).hexdigest():
        raise ValueError("Replay changed")
    print(json.dumps(dict(binary=digest, counts=counts, details=details), sort_keys=True))


if __name__ == "__main__":
    main()
