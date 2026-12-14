"""Check the delivered R1 SDK on two disjoint human-negative streams with synthetic probes."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_soak as soak
    from .pcr02_r1_human_terms import recordings
    from .pcr02_r1_longpair import negatives
else:
    import pcr02_r1_soak as soak
    from pcr02_r1_human_terms import recordings
    from pcr02_r1_longpair import negatives


REPLAY = "b21f1154d4e03a3f28dc0dd4c047368ea0bb539ff4a4759fbda94af80be0494d"


def prepare(clips, probes, seen):
    ordered = []
    for pcm in clips:
        key = sha256(pcm).digest()
        if not pcm or len(pcm) % 2 or key in seen:
            raise ValueError("Invalid or overlapping human PCM")
        seen.add(key)
        ordered.append(pcm)
    ordered.sort(key=lambda x: sha256(b"pcr02-r1-221" + x).digest())
    return soak.assemble(ordered, probes)


def streams(root):
    probes = [(w, x) for w, x in soak.development_clips(root) if w]
    if Counter(w for w, _ in probes) != {1: 35, 2: 35}:
        raise ValueError("Unbalanced synthetic controls")
    seen = set()
    for role, count in (("train", 9337), ("held", 7006)):
        clips = negatives(root) if role == "train" else [x for _, _, x in recordings(root).values()]
        if len(clips) != count:
            raise ValueError("Unexpected split size")
        data, targets = prepare(clips, probes, seen)
        length = len(data)//2
        identity = soak.field.delivery_identity(sha256(data).hexdigest(), length, True)
        yield role, identity, data, targets, sum(map(len, clips))//2


def assess(events, targets, samples, reference=None):
    hits, extras = soak.callback_score(events, targets, samples)
    result = dict(hits=[sum(targets[i][0] == w for i in hits) for w in (1, 2)],
                  extras=extras, missed=[i for i in range(len(targets)) if i not in hits])
    if reference is not None:
        result["paired"] = soak.paired_callbacks(events, reference, targets, samples)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--reference", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.plan and args.reference:
        parser.error("Use --dry-run for reference validation")
    infer = not (args.plan or args.dry_run)
    if infer and not args.replay:
        parser.error("Supply the delivered host --replay")
    rows = list(streams(args.root))
    lengths = {identity["pcm_sha256"]: len(data)//2 for _, identity, data, _, _ in rows}
    if len(lengths) != 2:
        raise ValueError("Expected two distinct streams")
    if args.plan:
        for _, identity, *_ in rows:
            print(json.dumps(identity, sort_keys=True))
        return
    if args.reference:
        with args.reference.open(encoding="utf-8") as lines:
            ids, ends = soak.field.delivery_reference(lines, lengths, True)
    report = dict(inference=infer, vendor_comparison=bool(infer and args.reference))
    for role, identity, data, targets, duration in rows:
        key = identity["pcm_sha256"]
        row = report[role] = dict(stream=identity, negative_samples=duration, targets=targets)
        if infer:
            exe = args.replay.resolve(strict=True)
            if sha256(exe.read_bytes()).hexdigest() != REPLAY:
                raise ValueError("Unexpected host SDK")
            row.update(soak.run(exe, data, targets, feed_only=True, sdk_identity=soak.sdk_models()[1]))
            if sha256(exe.read_bytes()).hexdigest() != REPLAY:
                raise ValueError("Replay changed")
            vendor = list(zip(ids[key], ends[key])) if args.reference else None
            row.update(assess(row["callbacks"], targets, lengths[key], vendor))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
