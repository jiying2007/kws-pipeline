"""Probe the 30 ms R1 frame phase using deterministic leading silence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

if __package__:
    from .pcr02_r1_recall import groups, classify, replay
else:
    from pcr02_r1_recall import groups, classify, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--all", action="store_true", help="Include every development group")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cases = [(name, i, label, pcm) for name, rows in groups(args.root)
             if args.all or name == "near-words" for i, (label, pcm) in enumerate(rows)]
    if len(cases) != (130 if args.all else 6):
        raise ValueError("Unexpected phase probe set")
    print(json.dumps(dict(clips=len(cases), phases_ms=30, lead_ms=600, tail_ms=250)), flush=True)
    if args.dry_run:
        return

    def probe(item):
        name, index, label, pcm = item
        results = {}
        for offset in range(30):
            data = bytes(32 * (600 + offset)) + pcm + bytes(32 * 250)
            outcome = classify(label, replay(args.replay, data))
            results.setdefault(outcome, []).append(offset)
        return dict(group=name, index=index, label=label, offsets=results)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(probe, cases):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
