"""Offline tempo sensitivity with untreated and unity-filter controls."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_qivw_pair import classify, replay
    from .pcr02_r1_stream import development_clips
else:
    from pcr02_qivw_pair import classify, replay
    from pcr02_r1_stream import development_clips


RATES = (None, 100, 80, 90, 110, 125, 150)


def transform(pcm, rate, ffmpeg):
    if rate is None:
        return pcm
    if rate not in RATES:
        raise ValueError("Unregistered tempo")
    cmd = [ffmpeg, "-nostdin", "-loglevel", "error", "-filter_threads", "1",
           "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "pipe:0",
           "-af", f"atempo={rate/100:.2f}", "-f", "s16le", "pipe:1"]
    data = subprocess.run(cmd, check=True, input=pcm, capture_output=True, timeout=30).stdout
    if not data or len(data)%2 or abs(len(data)-len(pcm)*100/rate) > 3200:
        raise ValueError("Invalid tempo output length")
    return data


def summarize(labels, results):
    if len(labels) != len(results) or any(len(row) != 3 for row in results):
        raise ValueError("Incomplete phase coverage")
    counts = Counter()
    profiles = []
    negatives = []
    for i, (word, row) in enumerate(zip(labels, results)):
        if word:
            hits = row.count("hit")
            counts[f"k{word}"] += hits
            counts["wrong"] += row.count("wrong_or_multiple")
            profiles.append(hits)
        elif row.count("negative_trigger"):
            negatives.append(i)
            counts["false_clips"] += row.count("negative_trigger")
    return dict(counts=counts, positives=profiles, negative_indices=negatives)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cases = development_clips(args.root)
    labels = [k for k, _ in cases]
    if Counter(labels) != {0: 60, 1: 35, 2: 35}:
        raise ValueError("Unexpected research set")
    programs = [p.resolve(strict=True) for p in (args.replay, args.ffmpeg)]
    def binaries():
        return [hashlib.sha256(p.read_bytes()).hexdigest() for p in programs]
    report = dict(binaries=binaries(), rates={}, inference=not args.dry_run)
    if not args.dry_run:
        for rate in RATES:
            def probe(item):
                label, pcm = item
                data = transform(pcm, rate, programs[1])
                rows = [classify(label, replay(programs[0], bytes(offset*2)+data+bytes(8960)))
                        for offset in (0, 160, 320)]
                return hashlib.sha256(data).digest(), rows
            with ThreadPoolExecutor(3) as pool:
                outputs = list(pool.map(probe, cases))
            summary = summarize(labels, [row for _, row in outputs])
            summary["digest"] = hashlib.sha256(b"".join(h for h, _ in outputs)).hexdigest()
            report["rates"][str(rate or "raw")] = summary
        if binaries() != report["binaries"]:
            raise ValueError("Binary changed")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
