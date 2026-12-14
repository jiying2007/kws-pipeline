"""Paired PCM precision stress test on isolated development WAVs, without end flush."""
import argparse
from array import array
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

if __package__:
    from . import pcr02_field_pair as field
    from .pcr02_r1_weak_repeat import PACK, replay
else:
    import pcr02_field_pair as field
    from pcr02_r1_weak_repeat import PACK, replay


def reduced(pcm, bits, nearest):
    if not 2 <= bits < 16 or not pcm or len(pcm) % 2:
        raise ValueError("Expected PCM16 and a reduced depth")
    data = array("h", pcm)
    if sys.byteorder != "little":
        data.byteswap()
    step = 1 << (16 - bits)
    # Signed arithmetic shift or nearest with ties toward +infinity.
    offset = step // 2 if nearest else 0
    upper = 32768 - step
    result = array("h", (min(upper, (v + offset) // step * step) for v in data))
    if sys.byteorder != "little":
        result.byteswap()
    return result.tobytes()


def majority(lanes):
    """Two distinct lanes within 120 ms, consuming votes at delivery."""
    if len(lanes) != 3:
        raise ValueError("Expected three replay lanes")
    pending, output = {}, []
    for end, word, lane in sorted((end, word, i) for i, events in enumerate(lanes)
                                  for word, end in events):
        votes = pending.setdefault(word, {})
        votes[lane] = end
        if sum(end - previous <= 1920 for previous in votes.values()) >= 2:
            output.append((word, end))
            votes.clear()
    return output


def compare(label, old, new):
    def score(events):
        ids = [word for word, _ in events]
        return bool(ids) if not label else ids == [label]
    before, after = score(old), score(new)
    return Counter(trials=1, original=int(before), reduced=int(after),
                   added=int(after and not before), removed=int(before and not after),
                   timing=int(old != new and [x[0] for x in old] == [x[0] for x in new]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--bits", type=int, choices=range(2, 16), default=12)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    exe = args.replay.resolve(strict=True)
    binary = sha256(exe.read_bytes()).hexdigest()
    cases = field.inputs(args.bundle / "audio", (args.bundle / "manifest.jsonl").read_text().splitlines())
    if any(row[0] != "development" for row in cases.values()):
        parser.error("Development cases only")

    def run(key):
        _, label, path, _ = cases[key]
        buf = BytesIO()
        field.stream(path, key, buf)
        pcm = buf.getvalue()
        versions = [pcm, reduced(pcm, args.bits, False), reduced(pcm, args.bits, True)]
        events = [] if args.dry_run else [replay(exe, PACK, v)[1] for v in versions]
        return label, [sha256(v).digest() for v in versions], events

    digest = sha256()
    totals, changes = {}, []
    keys = sorted(cases)
    with ThreadPoolExecutor(3) as pool:
        for key, (label, hashes, events) in zip(keys, pool.map(run, keys)):
            digest.update(bytes([label]) + b"".join(hashes))
            if not events:
                continue
            for method, new in zip(("floor", "nearest", "majority"), [*events[1:], majority(events)]):
                totals.setdefault(f"K{label}/{method}", Counter()).update(compare(label, events[0], new))
            if events[0] != events[1] or events[0] != events[2]:
                changes.append([key, label, events])
    if binary != sha256(exe.read_bytes()).hexdigest():
        raise ValueError("Changed replay binary")
    print(json.dumps(dict(binary=binary, bits=args.bits, dry_run=args.dry_run, count=len(keys),
                          inputs=digest.hexdigest(), totals=totals, changes=changes), sort_keys=True))


if __name__ == "__main__":
    main()
