"""Isolate a HI-MIA-CW event by zero-based group and clip from stress --details."""
import argparse
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_qivw_pair import parse_replay
    from .pcr02_r1_stress import load
    from .pcr02_r1_paths import WORDS, frames, greedy
else:
    from pcr02_qivw_pair import parse_replay
    from pcr02_r1_stress import load
    from pcr02_r1_paths import WORDS, frames, greedy


def event_peaks(rows, word, first, last):
    peaks = [(i, token) for i, token in greedy(rows) if first <= i <= last]
    if not peaks or peaks[0][0] != first or peaks[-1][0] != last:
        raise ValueError("Event boundaries do not match acoustic peaks")
    details = []
    for j, (index, token) in enumerate(peaks):
        item = dict(frame=index, best=token)
        if len(peaks) == 4:
            target = WORDS[word][j]
            if token != target:
                item.update(target=target, deficit=round(rows[index][token] - rows[index][target], 6),
                            above_blank=round(rows[index][target] - rows[index][0], 6))
        details.append(item)
    return details


def windows(clips, index):
    if not 0 <= index < len(clips):
        raise ValueError("Invalid clip index")
    yield "isolated", 0, clips[index]
    for count in (0, 1, 3):
        if index < count:
            continue
        start = index - count
        # Preserve both the 30 ms model and 10 ms level-control phase.
        pad = sum(map(len, clips[:start])) % 960
        prefix = bytes(pad) + b"".join(clips[start:index])
        yield f"aligned-{count}", len(prefix) // 2, prefix + clips[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--group", type=int, required=True)
    parser.add_argument("--clip", type=int, required=True)
    parser.add_argument("--replay", type=Path, action="append", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    groups, pcm = load(args.root)
    if not 0 <= args.group < len(groups):
        parser.error("Invalid group index")
    clips = [pcm[key] for key in list(groups.values())[args.group]]
    for name, start, data in windows(clips, args.clip):
        if args.dry_run:
            print(json.dumps(dict(window=name, start=start, samples=len(data) // 2)))
            continue
        for exe in args.replay:
            result = subprocess.run([exe.resolve()], input=data, capture_output=True,
                                    check=True, timeout=30)
            parse_replay(result, data)
            events = [json.loads(line) for line in result.stdout.splitlines()]
            bounds = [list(map(int, line.split()[1:])) for line in result.stderr.splitlines()
                      if line.startswith(b"R1_BOUNDS ")]
            if len(bounds) != len(events):
                raise ValueError("Expected trace-enabled replay")
            offsets = []
            rows = (frames(result.stderr, len(data) // 2)
                    if b"R1_PATH " in result.stderr else None)
            for e, (word, first, last) in zip(events, bounds):
                if (word != e["keyword_id"] or 720 + last * 480 != e["end_sample"]
                        or not 0 <= first <= last):
                    raise ValueError("Invalid frame trace")
                if e["end_sample"] > start:
                    offsets.append(dict(keyword=word, first=720 + first * 480 - start,
                                        end=e["end_sample"] - start))
                    if rows is not None:
                        offsets[-1]["peaks"] = event_peaks(rows, word, first, last)
            print(json.dumps(dict(window=name, variant=exe.parent.name, events=offsets)))


if __name__ == "__main__":
    main()
