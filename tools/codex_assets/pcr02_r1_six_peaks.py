"""Audit K1 events followed by a second XIAO WO on uninterrupted control streams."""
import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_r1_overlap import controls, development_clips, load, parse_replay
    from .pcr02_r1_paths import frames, greedy
    from .pcr02_r1_room_transfer import FOLDED, PACK, bounds, identity
else:
    from pcr02_r1_overlap import controls, development_clips, load, parse_replay
    from pcr02_r1_paths import frames, greedy
    from pcr02_r1_room_transfer import FOLDED, PACK, bounds, identity


def audit(targets, events, peaks):
    """Use labels only for scoring. Do not truncate lookahead at a label boundary."""
    starts = [s for _, s, _ in targets]
    positions = [p for p, _ in peaks]
    tokens = [k for _, k in peaks]
    if starts != sorted(set(starts)) or positions != sorted(set(positions)):
        raise ValueError("Unordered targets or peaks")
    totals = Counter()
    details = []
    for word, first, end in events:
        if word != 1:
            continue
        index = bisect_right(starts, end - 1) - 1
        if index < 0:
            raise ValueError("Event outside targets")
        label, start, stop = targets[index]
        kind = "cross" if first <= start else "k2" if label == 2 else "k1"
        totals[kind] += 1
        j = bisect_right(positions, end)
        exact = (j >= 4 and positions[j-4] == first and positions[j-1] == end
                 and tokens[j-4:j] == [1027, 1401, 1462, 2093])
        delay = None
        if exact and tokens[j:j+2] == [1462, 2093]:
            delay = positions[j+1] - end
            for limit in (320, 360, 400, 420, 480):
                if delay <= limit * 16:
                    totals[f"{kind}_within_{limit}"] += 1
        if kind != "k1" or (delay is not None and delay <= 7680):
            details.append(dict(index=index, label=label, kind=kind, first=first, end=end,
                                exact=exact, tail_ms=(end-positions[j-2])/16 if exact else None,
                                second_ms=delay/16 if delay is not None else None,
                                in_target=bool(exact and delay is not None and positions[j-2] > start
                                               and positions[j-2] <= stop and end+delay <= stop+4800)))
    return dict(counts=dict(totals), details=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--replay", required=True, type=Path, help="Host TRACE and PEAK_TRACE")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    exe = args.replay.resolve()
    report = dict(binary=sha256(exe.read_bytes()).hexdigest())
    groups, pcm = load(args.root / "himia-hardneg-20260928")
    probes = [(w, x) for w, x in development_clips(args.root) if w]
    for mode in ("clean", "mixed"):
        data, targets = controls(groups, pcm, probes, mode == "mixed")
        report[mode] = dict(pcm=sha256(data).hexdigest(), targets=len(targets))
        if args.dry_run:
            continue
        proc = subprocess.run([exe], input=data, capture_output=True, timeout=600, check=True)
        ids = parse_replay(proc, data)
        if identity(proc) != (FOLDED, PACK):
            raise ValueError("Unexpected model or pack")
        peaks = [(720 + 480*i, k) for i, k in greedy(frames(proc.stderr, len(data)//2))]
        report[mode].update(audit(targets, bounds(proc, ids), peaks),
                            events=sha256(proc.stdout).hexdigest())
    if sha256(exe.read_bytes()).hexdigest() != report["binary"]:
        raise ValueError("Changed replay")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
