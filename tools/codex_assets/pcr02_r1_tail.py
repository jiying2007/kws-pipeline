"""Measure callback progress beyond clip EOF. Never pad or flush a live session."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_field_pair import observed_delivery
    from .pcr02_r1_stream import development_clips
else:
    from pcr02_field_pair import observed_delivery
    from pcr02_r1_stream import development_clips


def decode(exe, pcm):
    run = subprocess.run([exe, "--delivery"], input=pcm, capture_output=True,
                         timeout=90, check=True)
    return parse_delivery(run, pcm)


def parse_delivery(run, pcm):
    ids, delivered = observed_delivery(run, len(pcm) // 2)
    bounds = [tuple(map(int, line.split()[1:])) for line in run.stderr.splitlines()
              if line.startswith(b"R1_BOUNDS ")]
    if len(bounds) != len(ids):
        raise ValueError("Expected TRACE for each event")
    events = []
    for i, (word, first, last) in enumerate(bounds):
        end = json.loads(run.stdout.splitlines()[i])["end_sample"]
        if word != ids[i] or not 0 <= first <= last or end != 720 + 480 * last:
            raise ValueError("Invalid event bounds")
        events.append((word, 720 + 480 * first, end, delivered[i]))
    return events


def measure(label, stop, original, extended):
    prefix = [e[:3] for e in extended if e[2] <= stop]
    if prefix != [e[:3] for e in original]:
        raise ValueError("Changing future input affected earlier decisions")
    matching = [e for e in extended if label and e[0] == label and e[1] <= stop
                and e[2] <= stop + 4800]
    result = Counter(original_hit=int(bool(label) and len(original) == 1 and original[0][0] == label),
                     matched=int(bool(matching)), extra=len(extended) - int(bool(matching)),
                     negative_events=0 if label else len(extended))
    if matching and not original:
        _, _, end, delivery = matching[0]
        result["new_k" + str(label)] += 1
        result["dependency_" + str((end - stop + 639) // 640)] += 1
        result["callback_" + str((delivery - stop + 639) // 640)] += 1
    return result


def probe(job):
    exe, label, pcm, speech = job
    original = decode(exe, pcm)
    out = {}
    for name, tail in (("silence", bytes(32000)), ("speech", speech),
                       ("gap80", bytes(2560) + speech[:-2560])):
        events = decode(exe, pcm + tail)
        short = decode(exe, pcm + tail[:8960])
        if [e[:3] for e in short] != [e[:3] for e in events]:
            raise ValueError("280 ms did not reproduce the full second")
        out[name] = measure(label, len(pcm) // 2, original, events)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    clips = development_clips(args.root)
    negatives = [pcm for label, pcm in clips if not label and len(pcm) >= 32000]
    if not negatives:
        parser.error("Expected at least one second of negative speech")
    jobs = [(args.replay.resolve(), label, pcm, negatives[i % len(negatives)][:32000])
            for i, (label, pcm) in enumerate(clips)]
    print(json.dumps(dict(clips=len(jobs), suffixes=len(negatives),
                          replay=hashlib.sha256(args.replay.read_bytes()).hexdigest())))
    if args.dry_run:
        return
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(probe, jobs))
    for condition in rows[0]:
        totals = Counter()
        for row in rows:
            totals.update(row[condition])
        print(json.dumps(dict(condition=condition, **totals), sort_keys=True))
    print(json.dumps(dict(recovered_in_all=sum(
        all(row[c]["matched"] and not row[c]["original_hit"] for c in row) for row in rows))))


if __name__ == "__main__":
    main()
