"""Paired live delivery regression across K1 and near-word tempo controls."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .pcr02_r1_protected_row import EVENT, variants
    from .pcr02_r1_weak_repeat import replay, PACK
    from .pcr02_r1_wu_pause import feed, human
    from .pcr02_r1_tempo import RATES, transform
else:
    from pcr02_r1_protected_row import EVENT, variants
    from pcr02_r1_weak_repeat import replay, PACK
    from pcr02_r1_wu_pause import feed, human
    from pcr02_r1_tempo import RATES, transform


def change(before, after):
    if before == after:
        return "same" if before else "quiet"
    if len(before) == 1 and before[0][0] == 1 and not after:
        return "removed"
    return "other_change"


def events(program, pcm, protected):
    if protected:
        return replay(program, EVENT, pcm)[1]
    return feed.observe([program], "--live-delivery", "block", pcm)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "candidate", "ffmpeg"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--protected", action="store_true",
                        help="Require the protected WO event identity on both replays")
    variants(mode)
    parser.add_argument("--dense", action="store_true", help="1 ms instead of 5 ms steps")
    args = parser.parse_args()
    paths = [p.resolve(strict=True) for p in (args.baseline, args.candidate, args.ffmpeg)]

    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in paths]

    initial = hashes()
    if initial[0] == initial[1]:
        parser.error("Expected distinct replays")
    cases = {}
    for i, (group, j, label, pcm, verdict) in enumerate(human.reviewed(args.root)):
        if label == 1 or (group == "near-words" and j in (1, 3, 5)):
            cases[i] = (("k1" if label else "wu") + "_" + verdict, pcm)
    if Counter(g for g, _ in cases.values()) != {
            "k1_accepted": 13, "k1_rejected": 22, "wu_accepted": 2, "wu_rejected": 1}:
        raise ValueError("Unexpected review coverage")
    phases = range(0, 30, 1 if args.dense else 5)
    report = dict(binaries=initial, trials=len(cases)*len(RATES)*len(phases), groups={}, changes=[])
    if args.protected:
        report["expected_event_model"] = EVENT
    if args.candidate_model:
        report["expected_models"] = [PACK, args.candidate_model]
    if not args.dry_run:
        digest = sha256()

        def run(job):
            i, pad, audio = job
            pcm = bytes(pad*32) + audio + bytes(8960)
            if args.candidate_model:
                before, after = [replay(p, m, pcm)[1] for p, m in zip(paths, report["expected_models"])]
            else:
                before, after = [events(p, pcm, args.protected) for p in paths[:2]]
            return i, pad, sha256(pcm).digest(), before, after

        with ThreadPoolExecutor(4) as pool:
            for rate in RATES:
                batch = [(i, transform(p, rate, paths[2])) for i, (_, p) in cases.items()]
                jobs = [(i, pad, p) for i, p in batch for pad in phases]
                for i, pad, key, before, after in pool.map(run, jobs):
                    digest.update(key)
                    result = change(before, after)
                    report["groups"].setdefault(cases[i][0], Counter())[result] += 1
                    if before != after:
                        report["changes"].append([i, rate, pad, before, after])
        if hashes() != initial:
            raise ValueError("Binary changed")
        report["digest"] = digest.hexdigest()
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
