"""Prepare and reconcile independent natural-negative review for paired KWS replay."""

import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
import re
import wave

from .pcr02_operating_point import digest, rate_interval, unique_keys


SAMPLES_PER_HOUR = 57_600_000
REVIEW_FIELDS = ("candidate_sha256", "batch", "clip_id", "path", "pcm_sha256",
                 "source_sha256", "samples", "reviewer_id", "verdict")
VERDICTS = ("negative", "target", "uncertain")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_candidate(path, batch_minutes):
    if batch_minutes <= 0:
        raise ValueError("batch minutes must be positive")
    raw = path.read_bytes()
    identity = sha(raw)
    rows, pcm_seen, source_seen = {}, set(), set()
    batch, within = 1, 0
    limit = 16_000 * 60 * batch_minutes
    for text in raw.decode("utf-8").splitlines():
        if not text.strip():
            continue
        row = json.loads(text, object_pairs_hook=unique_keys)
        key, audio = row["id"], row["path"]
        pcm = digest(row["pcm_sha256"], "candidate PCM")
        source = digest(row["wav_sha256"], "candidate source WAV")
        samples = row["samples"]
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError("invalid candidate clip identifier")
        if (not isinstance(audio, str) or not audio or audio.startswith(("=", "+", "-", "@", "\t", "\r", "\n"))
                or Path(audio).is_absolute()
                or ".." in Path(audio).parts or Path(audio).suffix.lower() != ".wav"):
            raise ValueError(f"invalid relative WAV path for {key}")
        if (key in rows or pcm in pcm_seen or source in source_seen or type(samples) is not int
                or not 0 < samples <= limit or row["expected"] != []):
            raise ValueError(f"duplicate, invalid, or non-negative candidate {key}")
        if within and within + samples > limit:
            batch, within = batch + 1, 0
        rows[key] = dict(candidate_sha256=identity, batch=f"{batch:04}", clip_id=key, path=audio,
                         pcm_sha256=pcm, source_sha256=source, samples=str(samples))
        pcm_seen.add(pcm)
        source_seen.add(source)
        within += samples
    if not rows:
        raise ValueError("empty candidate")
    return identity, rows


def write_batches(rows, directory):
    batches = {}
    for row in rows.values():
        batches.setdefault(row["batch"], []).append(row)
    directory.mkdir()
    for batch, clips in batches.items():
        with (directory / f"review-{batch}.csv").open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, REVIEW_FIELDS)
            writer.writeheader()
            writer.writerows(clips)
    return len(batches)


def verify_audio(root, row):
    path = (root / row["path"]).resolve()
    if root not in path.parents:
        raise ValueError("review WAV escapes audio root")
    raw = path.read_bytes()
    if sha(raw) != row["source_sha256"]:
        raise ValueError(f"review source WAV hash drift for {row['clip_id']}")
    with wave.open(BytesIO(raw), "rb") as audio:
        if audio.getparams()[:3] != (1, 2, 16_000) or audio.getnframes() != int(row["samples"]):
            raise ValueError(f"review PCM format or sample count drift for {row['clip_id']}")
        pcm = audio.readframes(audio.getnframes())
    if len(pcm) != int(row["samples"]) * 2 or sha(pcm) != row["pcm_sha256"]:
        raise ValueError(f"review PCM hash drift for {row['clip_id']}")


def collect(rows, root, review_files):
    seen, reviewed, counts = set(), {}, Counter()
    root = root.resolve(strict=True)
    for path in review_files:
        raw = path.read_bytes()
        reader = csv.DictReader(StringIO(raw.decode("utf-8-sig"), newline=""))
        if tuple(reader.fieldnames or ()) != REVIEW_FIELDS:
            raise ValueError(f"unexpected review columns in {path.name}")
        file_identity = sha(raw)
        for row in reader:
            key = row["clip_id"]
            expected = rows.get(key)
            if (None in row or None in row.values() or expected is None
                    or any(row[field] != value for field, value in expected.items())):
                raise ValueError(f"review scope or clip identity mismatch for {key}")
            decision, reviewer = row["verdict"].strip(), row["reviewer_id"].strip()
            if not decision and not reviewer:
                continue
            if not reviewer or decision not in VERDICTS or key in seen:
                raise ValueError(f"incomplete, invalid, or duplicate human review for {key}")
            verify_audio(root, row)
            seen.add(key)
            counts[decision] += 1
            if decision == "negative":
                evidence = json.dumps(dict(row, review_file_sha256=file_identity), sort_keys=True).encode()
                reviewed[key] = dict(kind="natural", pcm_sha256=row["pcm_sha256"], samples=int(row["samples"]),
                                     source_sha256=row["source_sha256"], targets=[],
                                     negative_review_sha256=sha(evidence))
    counts["unreviewed"] = len(rows) - len(seen)
    return counts, [reviewed[key] for key in rows if key in reviewed]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    plan = subs.add_parser("plan", help="write blank review batches")
    verify = subs.add_parser("collect", help="reconcile human verdicts and verify their audio")
    for action in (plan, verify):
        action.add_argument("--candidate", type=Path, required=True)
        action.add_argument("--batch-minutes", type=int, default=30)
        action.add_argument("--out", type=Path, help="write a new JSON report")
    plan.add_argument("--directory", type=Path, required=True)
    verify.add_argument("--audio-root", type=Path, required=True)
    verify.add_argument("--reviews", type=Path, nargs="+", required=True)
    verify.add_argument("--far-budget", type=float, required=True)
    try:
        args = parser.parse_args()
        identity, rows = load_candidate(args.candidate, args.batch_minutes)
        base = dict(candidate_sha256=identity, candidate_clips=len(rows),
                    candidate_hours=sum(int(row["samples"]) for row in rows.values()) / SAMPLES_PER_HOUR)
        if args.action == "plan":
            result = dict(base, batches=write_batches(rows, args.directory))
        else:
            if not math.isfinite(args.far_budget) or args.far_budget <= 0:
                raise ValueError("FAR budget must be finite and positive")
            counts, recordings = collect(rows, args.audio_root, args.reviews)
            hours = sum(row["samples"] for row in recordings) / SAMPLES_PER_HOUR
            result = dict(base, submitted_verdicts=counts, reviewed_negative_hours=hours,
                          minimum_hours_at_zero_events=rate_interval(0, 1, .9875)[1] / args.far_budget,
                          recordings=recordings)
        encoded = json.dumps(result, sort_keys=True)
        if args.out is not None:
            with args.out.open("x", encoding="utf-8") as file:
                file.write(encoded + "\n")
            if args.action == "collect":
                encoded = json.dumps({key: value for key, value in result.items() if key != "recordings"},
                                     sort_keys=True)
    except (KeyError, OSError, TypeError, ValueError, wave.Error, EOFError) as error:
        parser.error(str(error))
    print(encoded)


if __name__ == "__main__":
    main()
