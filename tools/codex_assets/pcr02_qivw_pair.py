"""Pair independent, sanitized QIVW SDK proposals with local R1 clip replay.

Never starts the vendor engine. Each clip has a fresh state, no padding,
and exactly one result row even if no event was reported.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_r1_stream import datasets, read_clip
else:
    from pcr02_r1_stream import datasets, read_clip

LIBRARY = "62c5ffe24278a9758cb0276d6e5b27d71bd0b988e484f38e16ee9151dd103321"
RESOURCE = "6ca1f9e21a797269d67fae7b89c0304a72d606f91990670906dfb4c40cd2152a"
# ID 1 = ni hao xiao wo (vendor slot 1), ID 2 = xiao wo xiao wo (slot 0).
PROTOCOL = "qivw-pcr02-sdk-850-650-16k-mono-s16le-640-reset-no-tail-v1"


def inputs(root, reader=read_clip):
    groups = list(datasets(root, reader))
    clips = groups[0][1][:20] + groups[1][1] + groups[3][1]
    manifest = root / "himia-hardneg-20260928/spark18-references.jsonl"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        path = Path(row["audio_path"])
        if path.parent.name not in {"probe", "speed-probe"}:
            raise ValueError("Unknown Spark input")
        label = {"你好小窝": 1, "小窝小窝": 2, "窝小窝": None}[row["text"]]
        if label != row["keyword_id"]:
            raise ValueError("Unexpected keyword ID")
        clips.append((label, reader(root / "spark-tts-20260928" / path.parent.name, path.name, row)))
    cases = {}
    for label, pcm in clips:
        key = hashlib.sha256(pcm).hexdigest()
        if key in cases or not pcm or len(pcm) % 2:
            raise ValueError("Duplicate or invalid PCM")
        cases[key] = (label or 0, pcm)
    if Counter(label for label, _ in cases.values()) != {1: 19, 2: 19, 0: 26}:
        raise ValueError("Expected 64 development clips")
    return cases


def identity(key, pcm):
    return sample_identity(key, len(pcm) // 2)


def sample_identity(key, samples):
    return dict(protocol=PROTOCOL, library_sha256=LIBRARY, resource_sha256=RESOURCE,
                pcm_sha256=key, samples=samples)


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def read_vendor(lines, cases):
    return read_reference(lines, {key: len(pcm) // 2 for key, (_, pcm) in cases.items()})


def read_reference(lines, lengths):
    results = {}
    for line in lines:
        row = json.loads(line, object_pairs_hook=unique_keys)
        if not isinstance(row, dict):
            raise ValueError("Expected object")
        key = row.get("pcm_sha256")
        if not isinstance(key, str) or key not in lengths or key in results:
            raise ValueError("Unknown or duplicate recording")
        slots = row.pop("slots", None)
        if (type(row.get("samples")) is not int or row.pop("completed", None) is not True
                or row != sample_identity(key, lengths[key])):
            raise ValueError("Incomplete result, extra fields or reference mismatch")
        if not isinstance(slots, list) or any(type(s) is not int or s not in (0, 1) for s in slots):
            raise ValueError("Expected ordered QIVW slots")
        results[key] = [2 - s for s in slots]
    if results.keys() != lengths.keys():
        raise ValueError("Missing results, including explicit zero-event clips")
    return results


def replay(program, pcm):
    result = subprocess.run([program.resolve()], input=pcm, capture_output=True,
                            check=True, timeout=30)
    return parse_replay(result, pcm)


def parse_replay(result, pcm):
    return parse_samples(result, len(pcm) // 2)


def parse_samples(result, samples):
    rows = [json.loads(line, object_pairs_hook=unique_keys) for line in result.stdout.splitlines()]
    stats = [line for line in result.stderr.splitlines() if line.startswith(b"bytes=")]
    if len(stats) != 1 or not stats[0].startswith(f"bytes={2 * samples} events={len(rows)} ".encode()):
        raise ValueError("Replay stats do not match input")
    for event in rows:
        if (type(event["keyword_id"]) is not int or event["keyword_id"] not in (1, 2)
                or type(event["slot"]) is not int or event["slot"] != 2 - event["keyword_id"]
                or type(event["end_sample"]) is not int or not 0 < event["end_sample"] <= samples):
            raise ValueError("Invalid R1 event")
    return [event["keyword_id"] for event in rows]


def classify(label, ids):
    if not label:
        return "negative_trigger" if ids else "negative_clear"
    if not ids:
        return "miss"
    if ids == [label]:
        return "hit"
    return "wrong_or_multiple"


def summarize(rows):
    counts, pairs = Counter(), Counter()
    for _, outcome, reference in rows:
        counts[outcome] += 1
        if reference is not None:
            pairs[(reference, outcome)] += 1
    return dict(clips=sum(counts.values()), r1=counts,
                pairs=[dict(qivw=q, r1=r, count=n) for (q, r), n in sorted(pairs.items())])


def evaluate(program, cases, vendor=None):
    binary = hashlib.sha256(program.read_bytes()).hexdigest()
    rows = []
    for key, (label, pcm) in cases.items():
        outcome = classify(label, replay(program, pcm))
        reference = classify(label, vendor[key]) if vendor is not None else None
        rows.append((label, outcome, reference))
    if binary != hashlib.sha256(program.read_bytes()).hexdigest():
        raise ValueError("Replay changed")
    groups = [dict(label=label, **summarize(row for row in rows if row[0] == label))
              for label in sorted({row[0] for row in rows})]
    return dict(**summarize(rows), replay_sha256=binary, vendor_comparison=vendor is not None,
                by_label=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--reference", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Print unlabeled input identities only")
    mode.add_argument("--dry-run", action="store_true", help="Check files without executing inference")
    mode.add_argument("--candidate-only", action="store_true", help="Explicitly omit the vendor comparison")
    args = parser.parse_args()
    if args.reference and (args.candidate_only or args.plan):
        parser.error("Reference is incompatible with this mode")
    cases = inputs(args.root)
    if args.plan:
        for key, (_, pcm) in cases.items():
            print(json.dumps(identity(key, pcm), sort_keys=True))
        return
    vendor = None
    if args.reference:
        with args.reference.open(encoding="utf-8") as f:
            vendor = read_vendor(f, cases)
    if args.dry_run:
        print(json.dumps(dict(clips=len(cases), vendor_rows_checked=bool(vendor), inference=False)))
        return
    if not args.replay or (not vendor and not args.candidate_only):
        parser.error("Supply --replay and either --reference or --candidate-only")
    print(json.dumps(evaluate(args.replay, cases, vendor)))


if __name__ == "__main__":
    main()
