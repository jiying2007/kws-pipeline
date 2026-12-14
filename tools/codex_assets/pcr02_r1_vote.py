"""Host-only causal phase comparison. All three runs see the same audio past startup."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_r1_stream import datasets, shuffled_datasets, repeated_datasets, development_clips
    from .pcr02_r1_soak import score
else:
    from pcr02_r1_stream import datasets, shuffled_datasets, repeated_datasets, development_clips
    from pcr02_r1_soak import score


def lane(exe, pcm, skip):
    audio = pcm[2*skip:]
    result = subprocess.run([exe], input=audio, capture_output=True, check=True, timeout=180)
    score(result, len(audio)//2, [], require_control=False)
    events = []
    for line in result.stderr.splitlines():
        if line.startswith(b"R1_BOUNDS "):
            word, first, end = map(int, line.split()[1:])
            events.append((skip + 720 + end*480, word, skip + 720 + first*480, skip))
    return events


def vote(events, quorum, window=2400, disjoint=False):
    pending = {1: {}, 2: {}}
    allowed = {1: 0, 2: 0}
    output = []
    for end, word, first, source in sorted(events):
        if (first if disjoint else end) < allowed[word]:
            continue
        group = pending[word]
        for key in list(group):
            if end - group[key] > window:
                del group[key]
        group[source] = end
        if len(group) >= quorum:
            output.append((end, word, first, source))
            group.clear()
            allowed[word] = end + (1 if disjoint else 24000)
    return output


def match(events, targets):
    hits = {}
    extra = 0
    for end, word, first, _ in events:
        for i, (label, start, stop) in enumerate(targets):
            if i not in hits and word == label and start < first <= stop and end <= stop + 4800:
                hits[i] = end
                break
        else:
            extra += 1
    return hits, extra


def compare(lanes, targets):
    combined = sum(lanes, [])
    base, _ = match(lanes[0], targets)
    counts = Counter(targets=len(targets))
    for name, events in (("base", lanes[0]), ("any", vote(combined, 1)),
                         ("two", vote(combined, 2)), ("all", vote(combined, 3)),
                         ("any_span", vote(combined, 1, disjoint=True)),
                         ("two_span", vote(combined, 2, disjoint=True))):
        hits, extra = match(events, targets)
        counts[name] = len(hits)
        counts[name + "_extra"] = extra
        if name != "base":
            counts[name + "_loss"] = len(base.keys() - hits.keys())
            counts[name + "_gain"] = len(hits.keys() - base.keys())
            for i in hits.keys() & base.keys():
                blocks = (hits[i]+639)//640 - (base[i]+639)//640
                counts[name + "_later"] += int(blocks > 0)
                counts[name + "_earlier"] += int(blocks < 0)
    return counts


def phase_case(exe, case):
    label, pcm = case
    total = Counter()
    for shift in range(10):
        start = 16 * (620 + shift)
        data = bytes(start*2) + pcm + bytes(8000)
        lanes = [lane(exe, data, offset) for offset in (0, 160, 320)]
        target = [(label, start, start + len(pcm)//2)] if label else []
        for i in range(3):
            total.update(compare(lanes[i:] + lanes[:i], target))
    return label, total


def stream_case(exe, item):
    name, clips = item
    data = bytearray()
    targets = []
    for label, pcm in clips:
        start = len(data)//2
        data.extend(pcm)
        if label:
            targets.append((label, start, len(data)//2))
    lanes = [lane(exe, data, offset) for offset in (0, 160, 320)]
    if not lanes[0] and targets:
        raise ValueError("Missing positive control")
    return name, compare(lanes, targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--mode", choices=("phase", "standard", "order", "repeat"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    exe = args.replay.resolve()
    digest = sha256(exe.read_bytes()).hexdigest()
    if args.mode == "phase":
        jobs = development_clips(args.root)
    elif args.mode == "standard":
        jobs = list(datasets(args.root))
    elif args.mode == "order":
        jobs = list(shuffled_datasets(args.root, 8))
    else:
        jobs = list(repeated_datasets(args.root))
    print(json.dumps(dict(mode=args.mode, jobs=len(jobs), binary=digest)), flush=True)
    if args.dry_run:
        return
    operation = phase_case if args.mode == "phase" else stream_case
    groups = {}
    with ThreadPoolExecutor(4) as pool:
        for key, counts in pool.map(lambda item: operation(exe, item), jobs):
            groups.setdefault(key, Counter()).update(counts)
    if digest != sha256(exe.read_bytes()).hexdigest():
        raise ValueError("Replay changed")
    print(json.dumps(groups, sort_keys=True))


if __name__ == "__main__":
    main()
