"""Repeatable Linux host test of synthetic clip tails and adjacent negatives."""
import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .pcr02_native_host import sdk_control
    from .pcr02_r1_soak import run, sdk_models
    from .pcr02_r1_stream import development_clips
else:
    from pcr02_native_host import sdk_control
    from pcr02_r1_soak import run, sdk_models
    from pcr02_r1_stream import development_clips


def joined(negatives, gap_ms, minimum=115200000):
    """Finish the last permutation so all clips have equal exposure."""
    if not negatives or any(not x or len(x) % 2 for x in negatives) or gap_ms < 0 or minimum <= 0:
        raise ValueError("Expected nonempty PCM16 clips, valid gap and length")
    data, starts, cycle = bytearray(), [], 0
    gap = bytes(gap_ms * 32)
    while len(data) < minimum:
        seed = cycle.to_bytes(4, "big")
        for clip in sorted(negatives, key=lambda x: sha256(seed + x).digest()):
            starts.append(len(data)//2)
            data.extend(clip)
            data.extend(gap)
        cycle += 1
    return data, starts, cycle


def controls(data, starts, delivery):
    """Preserve 480/640 sample phase and duration when muting neighbors."""
    i = bisect_right(starts, delivery - 1) - 1
    if i < 2 or delivery > len(data)//2:
        raise ValueError("Insufficient preceding clips")
    a, b, c = starts[i-2:i+1]
    left = max(0, (a//1920 - 3)*1920)
    right = min(len(data)//2, delivery + 9600)
    for name, lo, hi in (("original", a, a), ("mute_earlier", a, b),
                         ("mute_later", b, c), ("mute_following", c, right)):
        chunk = data[left*2:right*2]
        chunk[(lo-left)*2:(hi-left)*2] = bytes((hi-lo)*2)
        yield name, chunk, (delivery-left-1)//640


def evaluate(exe, clips):
    identity = sdk_models()[1]
    tails, streams = {}, {}
    for ms in (0, 500, 1000):
        counts = Counter()
        for label, pcm in clips:
            events, _ = sdk_control(exe, pcm + bytes(32*ms), identity)
            ids = [word for word, _ in events]
            correct = ids == ([label] if label else [])
            counts[f"label_{label or 0}_{'ok' if correct else 'error'}"] += 1
        tails[ms] = dict(counts)
    for ms in (0, 500):
        data, starts, cycles = joined([x for w, x in clips if not w], ms)
        report = run(exe, data, [], feed_only=True, sdk_identity=identity)
        report.update(samples=len(data)//2, cycles=cycles, sha256=sha256(data).hexdigest())
        probes = []
        for word, end in report["callbacks"]:
            probe = {}
            for name, chunk, block in controls(data, starts, end):
                events, _ = sdk_control(exe, chunk, identity)
                probe[name] = (word, block) in events
            probes.append(probe)
        report["same_callback_block"] = probes
        streams[ms] = report
    return dict(synthetic_only=True, tails_ms=tails, negative_gap_ms=streams)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    clips = development_clips(args.build)
    exe = args.replay.resolve(strict=True)
    result = (dict(clips=len(clips), negative=sum(not w for w, _ in clips), inference=False)
              if args.dry_run else evaluate(exe, clips))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
