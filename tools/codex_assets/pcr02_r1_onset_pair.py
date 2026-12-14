"""Blind independent QIVW plan and paired feed-only checks at sensitive KWS onsets."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path

if __package__:
    from . import pcr02_qivw_pair as pair, pcr02_r1_weak_repeat as audit
    from .pcr02_r1_paths import reviewed
    from .pcr02_r1_protected_row import EVENT, variants
else:
    import pcr02_qivw_pair as pair
    import pcr02_r1_weak_repeat as audit
    from pcr02_r1_paths import reviewed
    from pcr02_r1_protected_row import EVENT, variants


# Pairs of adjacent samples at the preselected transitions, plus the zero origin.
OFFSETS = (0, 1, 2, 143, 144, 145, 155, 156, 166, 167, 357, 358, 359, 360, 361)
LABELS = {24: 1, 43: 1, 44: 2, 61: 1, 72: 1, 73: 2, 113: 0, 117: 0, 127: 1}


def cases(clips, offsets=OFFSETS):
    for i, label in LABELS.items():
        _, _, word, audio, verdict = clips[i]
        if label != word or not audio or len(audio) % 2 or verdict not in ("accepted", "rejected"):
            raise ValueError("Unexpected development clip")
        for lead in (0, 9600):
            for shift in offsets:
                pcm = bytes(2 * (lead + shift)) + audio + bytes(16000)
                yield i, lead, shift, verdict, sha256(pcm).hexdigest(), pcm


def lengths(jobs):
    sizes = {}
    for _, _, _, _, key, pcm in jobs:
        if key in sizes:
            raise ValueError("Duplicate onset input")
        sizes[key] = len(pcm) // 2
    return sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Tempo R host replay")
    parser.add_argument("--candidate", type=Path, help="Host replay, defaults to protected C identity")
    variants(parser.add_mutually_exclusive_group())
    parser.add_argument("--fine", action="store_true", help="Use all 480 offsets instead of selected transitions")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--reference", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    clips = list(reviewed(args.root))
    offsets = range(480) if args.fine else OFFSETS
    sizes = lengths(cases(clips, offsets))
    if args.plan:
        for key in sorted(sizes):
            print(json.dumps(pair.sample_identity(key, sizes[key]), sort_keys=True))
        return
    vendor = None
    if args.reference:
        with args.reference.open(encoding="utf-8") as lines:
            vendor = pair.read_reference(lines, sizes)
    if args.dry_run:
        print(json.dumps(dict(inputs=len(sizes), reference=vendor is not None, inference=False)))
        return
    if not args.baseline or not args.candidate:
        parser.error("Paired audit requires both replays")

    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in (args.baseline, args.candidate)]

    initial = hashes()
    expected = args.candidate_model or EVENT
    if initial[0] == initial[1]:
        parser.error("Expected distinct programs")

    def run(job):
        i, lead, shift, verdict, key, pcm = job
        def result(program, model):
            _, events = audit.replay(program, model, pcm)
            return pair.classify(LABELS[i], [word for word, _ in events])
        before = result(args.baseline, audit.PACK)
        after = result(args.candidate, expected)
        ref = pair.classify(LABELS[i], vendor[key]) if vendor is not None else None
        return i, lead, shift, verdict, key, before, after, ref

    groups, comparisons, digest = {}, Counter(), sha256()
    with ThreadPoolExecutor(4) as pool:
        jobs = cases(clips, offsets)
        while batch := list(islice(jobs, 32)):
            for i, lead, _, verdict, key, before, after, ref in pool.map(run, batch):
                digest.update(bytes.fromhex(key))
                group = f"{i}/{lead}/{verdict}"
                groups.setdefault(group, Counter())[before + "/" + after] += 1
                if ref is not None:
                    comparisons[group + "/" + ref + "/" + after] += 1
    if hashes() != initial:
        raise ValueError("Replay changed during comparison")
    print(json.dumps(dict(inputs=len(sizes), digest=digest.hexdigest(), binaries=initial,
                          baseline_candidate=groups, qivw_candidate=comparisons), sort_keys=True))


if __name__ == "__main__":
    main()
