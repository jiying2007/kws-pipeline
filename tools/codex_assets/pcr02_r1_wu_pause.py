"""Matched onset and pause controls for Chinese near words and both targets."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path

if __package__:
    from .pcr02_r1_cooldown import human, feed
else:
    from pcr02_r1_cooldown import human, feed


def variants(audio, phases, gaps):
    begin, end = human.edges(audio)
    cut = begin + human.quiet_cut(audio[begin:end])
    for gap in gaps:
        common = audio[begin:cut] + bytes(32 * gap) + audio[cut:] + bytes(16000)
        for offset in phases:
            lead = bytes(2 * offset)
            yield gap, offset, lead + audio[:begin] + common, lead + bytes(begin) + common


def cases(root, fine):
    near = [(label, audio) for group, _, label, audio, _ in human.reviewed(root)
            if group == "near-words"]
    targets = [(label, audio) for label, audio in feed.field.pair.inputs(root).values() if label]
    if len(near) != 6 or any(label for label, _ in near) or Counter(
            label for label, _ in targets) != {1: 19, 2: 19}:
        raise ValueError("Unexpected development coverage")
    for index, (label, audio) in enumerate(near + targets):
        if fine and index not in (1, 5):
            continue
        phases = range(480) if fine else range(0, 480, 160 if label else 16)
        for gap, offset, original, muted in variants(audio, phases, (0,) if fine else (0, 120, 180, 240, 300)):
            yield (label, index, gap, offset), original, muted


def reference_lengths(jobs):
    lengths = {}
    for _, intact, muted in jobs:
        for pcm in (intact, muted):
            lengths[sha256(pcm).hexdigest()] = len(pcm) // 2
    return lengths


def classify(label, events):
    return outcome(label, [word for word, _ in events])


def outcome(label, words):
    if not words:
        return "miss" if label else "quiet"
    if label:
        return "hit" if words == [label] else "other"
    return "K1" if words == [1] else "other"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Unique PCM identities for independent QIVW replay")
    mode.add_argument("--reference", type=Path, help="Completed QIVW JSONL matching the plan")
    parser.add_argument("--fine", action="store_true", help="Unpaused near words 1 and 5, one sample steps")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    pair_api = feed.field.pair
    vendor = None
    if args.plan or args.reference:
        lengths = reference_lengths(cases(args.root, args.fine))
        if args.plan:
            for key, size in lengths.items():
                print(json.dumps(pair_api.sample_identity(key, size), sort_keys=True))
            return
        with args.reference.open(encoding="utf-8") as lines:
            vendor = pair_api.read_reference(lines, lengths)
        if args.dry_run:
            print(json.dumps(dict(verified_inputs=len(vendor))))
            return
    if not args.replay:
        parser.error("--replay required for candidate audit")
    replay = args.replay.resolve()
    initial = sha256(replay.read_bytes()).hexdigest()
    digest = sha256()
    counts, offsets, comparisons = Counter(), [], Counter()
    jobs = cases(args.root, args.fine)

    def run(job):
        key, *pair = job
        values = []
        for pcm in pair:
            digest_bytes = sha256(pcm).digest()
            result = "dry" if args.dry_run else classify(
                key[0], feed.observe([replay], "--live-delivery", "block", pcm)[1])
            values.append((digest_bytes, result))
        return key, values

    with ThreadPoolExecutor(4) as pool:
        while block := list(islice(jobs, 32)):
            for key, pair in pool.map(run, block):
                label, index, gap, offset = key
                group = f"K{label}" if label else f"near{index}"
                digest.update(str(key).encode())
                for fingerprint, _ in pair:
                    digest.update(fingerprint)
                left, right = (row[1] for row in pair)
                counts[f"{group}/{gap}/{left}/{right}"] += 1
                if vendor is not None:
                    for kind, (fingerprint, result) in zip(("intact", "muted"), pair):
                        reference = outcome(label, vendor[fingerprint.hex()])
                        comparisons[f"{group}/{gap}/{kind}/{reference}/{result}"] += 1
                if args.fine and not args.dry_run and (left, right) != ("quiet", "quiet"):
                    offsets.append([index, offset, left, right])
    if sha256(replay.read_bytes()).hexdigest() != initial:
        raise ValueError("Replay changed during audit")
    print(json.dumps(dict(replay=initial, inputs=digest.hexdigest(), pairs=sum(counts.values()),
                          counts=counts, fine_events=offsets, qivw_r1=comparisons), sort_keys=True))


if __name__ == "__main__":
    main()
