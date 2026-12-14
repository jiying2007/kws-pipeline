"""Check target lead preservation independently of prefix, frame phase and silence length."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_human_join as join, pcr02_qivw_pair as pair
else:
    import pcr02_r1_human_join as join
    import pcr02_qivw_pair as pair


def matched(left, right):
    """Factorial control, with no change to the absolute onset or the final block."""
    for zero in (False, True):
        items = {name: (pcm, start) for name, pcm, _, start in join.variants(left, right, zero)
                 if name in ("raw", "right")}
        raw, anchor = items["raw"]
        alone, pos = items["right"]
        begin = join.edges(right)[0]
        seam = 2*anchor-begin
        target = bytes(begin)+right[begin:] if zero else right
        if (pos != anchor or raw[:seam] != bytes(seam-len(left))+left or
                raw[seam:] != target+bytes(16000) or alone != bytes(seam)+raw[seam:]):
            raise ValueError("Prefix replacement changed the target")
        yield "zero" if zero else "intact", raw, alone


def jobs(root, phase):
    clips = list(pair.inputs(root).values())
    if phase:
        for i, (word, pcm) in enumerate(clips):
            if word != 2:
                continue
            begin, _ = join.edges(pcm)
            for ms in range(30):
                for duration in (600, 1920):
                    if begin > duration*32:
                        raise ValueError("Target lead exceeds phase anchor")
                    pad = bytes(32*(duration+ms)-begin)
                    tail = pcm[begin:]+bytes(16000)
                    yield f"{i}/{duration}", ms, pad+pcm[:begin]+tail, pad+bytes(begin)+tail
    else:
        for speaker, term, i, left, right in join.sources(root, True):
            if i == 7:
                if clips[56] != (2, right):
                    raise ValueError("Unexpected transfer target")
                for name, raw, alone in matched(left, right):
                    yield name, (speaker, term), raw, alone


def evaluate(path, items, dry_run):
    def run(job):
        name, index, a, b = job
        if len(a) != len(b):
            raise ValueError("Duration changed")
        fingerprints = sha256(a).digest()+sha256(b).digest()
        events = [] if dry_run else [join.tail.decode(path, pcm) for pcm in (a,b)]
        return name, index, fingerprints, events

    digest, outputs = sha256(), sha256()
    totals, changed, misses = defaultdict(Counter), defaultdict(list), defaultdict(list)
    with ThreadPoolExecutor(4) as pool:
        for name, index, inputs, events in pool.map(run, items):
            digest.update(inputs)
            stats = totals[name]
            stats["pairs"] += 1
            if dry_run:
                continue
            outputs.update(json.dumps(events).encode()+b"\n")
            a, b = [[e[0] for e in row] for row in events]
            stats.update(a=int(a == [2]), b=int(b == [2]), lost=int(a == [2] and b != [2]),
                         gained=int(b == [2] and a != [2]), other=int(any(x not in ([], [2]) for x in (a,b))),
                         event_changes=int(events[0] != events[1]))
            if a != b:
                changed[name].append(index)
            if a != [2]:
                misses[name].append(index)
    result = dict(inputs=digest.hexdigest(), totals=totals)
    if not dry_run:
        result.update(events=outputs.hexdigest(), changed=changed, misses=misses)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--phase", action="store_true", help="Use all development64 K2 clips, no speech prefix")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    path = args.replay.resolve(strict=True)
    digest = sha256(path.read_bytes()).hexdigest()
    report = evaluate(path, jobs(args.root, args.phase), args.dry_run)
    groups, count = (38, 30) if args.phase else (2, 180)
    if len(report["totals"]) != groups or any(v["pairs"] != count for v in report["totals"].values()):
        raise ValueError("Incomplete coverage")
    if digest != sha256(path.read_bytes()).hexdigest():
        raise ValueError("Replay changed")
    print(json.dumps(dict(replay=digest, phase=args.phase, dry_run=args.dry_run, **report), sort_keys=True))


if __name__ == "__main__":
    main()
