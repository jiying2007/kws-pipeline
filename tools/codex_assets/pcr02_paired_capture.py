"""Plan matched Mandarin capture and prepare reviewed development manifests."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import sys
import wave

from tools import validate_real_human_development_corpus as corpus


PROMPTS = (
    ("你好小窝", 1), ("小窝小窝", 2),
    ("你好小布", None), ("小布小布", None),
    ("你好小屋", None), ("小屋小屋", None),
)
SESSION_FIELDS = ("speaker_id", "session_id", "room_id", "device_id", "route_sha256",
                  "distance_m", "azimuth_deg", "consent_scope")
REVIEW_FIELDS = ("recording", "heard_text", "start_sample", "end_sample", "reviewed")
SAMPLE_RATE = 16000


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def schedule(participants, holdout, sessions, repeats, seed):
    if not 4 <= participants <= 80 or not 2 <= holdout <= participants - 2:
        raise ValueError("invalid participant or holdout counts")
    if not 2 <= sessions <= 4 or not 1 <= repeats <= 5:
        raise ValueError("invalid session or repetition count")
    if not 0 <= seed <= (1 << 31) - 1:
        raise ValueError("invalid seed")
    if participants * sessions * repeats * len(PROMPTS) > 10000:
        raise ValueError("capture plan too large")
    rng = random.Random(seed)
    people = [f"spk-{i:03d}" for i in range(1, participants + 1)]
    excluded = set(rng.sample(people, holdout))
    rows = []
    for speaker in people:
        role = "holdout" if speaker in excluded else "fit"
        for session_number in range(1, sessions + 1):
            session = f"{speaker}-s{session_number:02d}"
            items = list(PROMPTS) * repeats
            rng.shuffle(items)
            for order, (prompt, keyword) in enumerate(items, 1):
                recording = f"{session}-r{order:02d}"
                rows.append(dict(recording=recording, speaker_id=speaker, session_id=session,
                                 cohort=role, order=order, prompt=prompt, keyword=keyword))
    return dict(schema_version=1, participants=participants, holdout=holdout, sessions=sessions,
                repeats=repeats, seed=seed, tasks=rows)


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def create_output(path):
    path = corpus.absolute_path(path)
    parent = corpus.open_directory(path.parent)
    try:
        os.mkdir(path.name, mode=0o700, dir_fd=parent)
    finally:
        os.close(parent)
    return path


def write_plan(args):
    plan = schedule(args.participants, args.holdout, args.sessions, args.repeats, args.seed)
    output = create_output(args.output)
    with (output / "plan.json").open("xb") as target:
        target.write(canonical(plan))
    tasks = plan["tasks"]
    write_csv(output / "capture.csv", tuple(tasks[0]), tasks)
    identities = sorted({(task["speaker_id"], task["session_id"]) for task in tasks})
    write_csv(output / "sessions.csv", SESSION_FIELDS,
              (dict(speaker_id=speaker, session_id=session) for speaker, session in identities))
    write_csv(output / "review.csv", REVIEW_FIELDS,
              (dict(recording=task["recording"]) for task in tasks))
    return dict(capture_requests=len(tasks), fit_speakers=args.participants - args.holdout,
                holdout_speakers=args.holdout, plan_sha256=sha256(canonical(plan)).hexdigest())


def read_csv(path, fields, key):
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError("invalid capture CSV header")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("invalid capture CSV row")
            item = row[key]
            if not item or item in result or len(result) >= 10000:
                raise ValueError("missing, duplicate or excessive capture CSV identity")
            result[item] = row
    return result


def capture_row(root_fd, task, session, review, seen):
    recording = task["recording"]
    relative = f"{task['speaker_id']}/{task['session_id']}/{recording}.wav"
    if review["reviewed"] != "yes" or review["heard_text"] != task["prompt"]:
        raise ValueError("reviewed utterance does not match planned prompt")
    if session["speaker_id"] != task["speaker_id"]:
        raise ValueError("capture session identity differs from plan")
    if session["consent_scope"] != "research-kws-development":
        raise ValueError("declared research consent is missing")
    route = session["route_sha256"]
    if len(route) != 64 or any(ch not in "0123456789abcdef" for ch in route):
        raise ValueError("capture route fingerprint is missing or invalid")
    fd = corpus.open_file(root_fd, tuple(relative.split("/")))
    with open(fd, "rb") as source:
        before = corpus.snapshot(os.fstat(source.fileno()))
        with wave.open(source, "rb") as wav:
            if wav.getparams()[:3] != (1, 2, SAMPLE_RATE) or not 0 < wav.getnframes() <= 3600 * SAMPLE_RATE:
                raise ValueError("capture WAV must be nonempty 16 kHz mono PCM16")
            samples = wav.getnframes()
            payload = sha256()
            remaining = samples
            while remaining:
                chunk = wav.readframes(min(65536, remaining))
                if not chunk or len(chunk) % 2:
                    raise ValueError("capture WAV has incomplete PCM")
                payload.update(chunk)
                remaining -= len(chunk) // 2
            pcm_sha = payload.hexdigest()
        if pcm_sha in seen:
            raise ValueError("duplicate PCM across capture tasks or cohorts")
        source.seek(0)
        digest = sha256()
        for chunk in iter(lambda: source.read(131072), b""):
            digest.update(chunk)
        after = corpus.snapshot(os.fstat(source.fileno()))
        if before != after:
            raise ValueError("capture WAV changed during inspection")
    seen.add(pcm_sha)
    start = int(review["start_sample"])
    end = int(review["end_sample"])
    if not 0 <= start < end <= samples:
        raise ValueError("review interval outside capture PCM")
    distance, azimuth = float(session["distance_m"]), float(session["azimuth_deg"])
    if not (math.isfinite(distance) and 0 <= distance <= 10 and 0 <= azimuth < 360):
        raise ValueError("invalid capture geometry")
    tags = ["speech"] + (["rear"] if 135 <= azimuth <= 225 else [])
    expected = [] if task["keyword"] is None else [dict(
        keyword_id=task["keyword"], start_s=start / SAMPLE_RATE, end_s=end / SAMPLE_RATE)]
    row = dict(recording=recording, input_path=relative, input_sha256=digest.hexdigest(),
               input_bytes=before[2], duration_s=samples / SAMPLE_RATE, speaker_id=task["speaker_id"],
               session_id=task["session_id"], source_id=recording, room_id=session["room_id"],
               device_id=session["device_id"], distance_m=distance, azimuth_deg=azimuth,
               tags=tags, expected=expected, capture=dict(sample_rate_hz=SAMPLE_RATE, channels=1,
                                                          sample_format="pcm_s16le"),
               consent_scope="research-kws-development", retention_class="restricted-raw-audio")
    return row, pcm_sha, samples, start, end


def read_syllable_reviews(path, tasks):
    value = corpus.read_manifest(corpus.absolute_path(path))
    if (type(value) is not dict or set(value) != {"schema", "recordings"}
            or value["schema"] != "pcr02-syllable-review-v1"
            or type(value["recordings"]) is not list or not 0 < len(value["recordings"]) <= len(tasks)):
        raise ValueError("invalid syllable review manifest")
    result = {}
    names = {task["recording"] for task in tasks}
    for item in value["recordings"]:
        if type(item) is not dict or set(item) != {"recording", "pcm_sha256", "syllables"}:
            raise ValueError("invalid syllable review row")
        recording = item["recording"]
        if type(recording) is not str or recording not in names or recording in result:
            raise ValueError("unknown or duplicate syllable review identity")
        result[recording] = item
    return result


def verified_syllables(item, heard_text, pcm_sha, start, end):
    if item["pcm_sha256"] != pcm_sha:
        raise ValueError("syllable review PCM identity mismatch")
    spans = item["syllables"]
    if type(spans) is not list or len(spans) != len(heard_text):
        raise ValueError("syllable review must cover the accepted transcript")
    previous_end = start
    for char, span in zip(heard_text, spans):
        if (type(span) is not list or len(span) != 3 or span[0] != char
                or any(type(point) is not int for point in span[1:])
                or not previous_end <= span[1] < span[2] <= end):
            raise ValueError("invalid syllable order or interval")
        previous_end = span[2]
    if spans[0][1] != start or previous_end != end:
        raise ValueError("syllable and whole-utterance boundaries differ")
    return spans


def intake(args):
    audio_root = corpus.absolute_path(args.audio_root)
    output = corpus.absolute_path(args.output)
    if output == audio_root or audio_root in output.parents:
        raise ValueError("output must be outside raw audio root")
    plan = corpus.read_manifest(corpus.absolute_path(args.plan / "plan.json"))
    keys = ("participants", "holdout", "sessions", "repeats", "seed")
    if (type(plan) is not dict or any(type(plan.get(key)) is not int for key in keys)
            or plan != schedule(*(plan[key] for key in keys))):
        raise ValueError("capture plan differs from deterministic schedule")
    sessions = read_csv(args.plan / "sessions.csv", SESSION_FIELDS, "session_id")
    reviews = read_csv(args.plan / "review.csv", REVIEW_FIELDS, "recording")
    tasks = plan["tasks"]
    syllable_path = getattr(args, "syllable_review", None)
    syllable_reviews = read_syllable_reviews(syllable_path, tasks) if syllable_path else {}
    if set(sessions) != {t["session_id"] for t in tasks} or set(reviews) != {t["recording"] for t in tasks}:
        raise ValueError("capture session or review coverage mismatch")
    fingerprint = sha256(canonical(plan)).hexdigest()
    split = {name: dict(schema_version=1, dataset_id=f"pcr02-{fingerprint[:16]}-{name}",
                       corpus_role="development-feedback", recordings=[])
             for name in ("fit", "holdout")}
    counts = {name: Counter() for name in split}
    syllable_rows = {name: [] for name in split}
    seen = set()
    clips, word_ends = [], []
    root = corpus.open_directory(audio_root)
    try:
        for task in tasks:
            role, recording, session = task["cohort"], task["recording"], task["session_id"]
            row, pcm_sha, samples, start, end = capture_row(root, task, sessions[session], reviews[recording], seen)
            split[role]["recordings"].append(row)
            counts[role][task["prompt"]] += 1
            if recording in syllable_reviews:
                spans = verified_syllables(syllable_reviews[recording], reviews[recording]["heard_text"],
                                           pcm_sha, start, end)
                syllable_rows[role].append(dict(recording=recording, pcm_sha256=pcm_sha,
                                                keyword_id=task["keyword"] or 0, samples=samples,
                                                syllables=spans, route_sha256=sessions[session]["route_sha256"]))
            if role == "holdout":
                label = task["keyword"] or 0
                clips.append(dict(wav=row["input_path"], pcm_sha256=pcm_sha, kind="human_clip", label=label))
                if label:
                    word_ends.append(dict(pcm_sha256=pcm_sha, word_end_sample=end))
        validated = {role: corpus.validate(value, root) for role, value in split.items()}
    finally:
        os.close(root)
    create_output(output)
    for role, value in split.items():
        corpus.publish_summary(output / f"{role}.json", canonical(value))
    replay_sha = {}
    for name, rows in (("holdout-clips.jsonl", clips), ("holdout-word-ends.jsonl", word_ends)):
        data = b"".join(canonical(row) + b"\n" for row in rows)
        corpus.publish_summary(output / name, data)
        replay_sha[name] = sha256(data).hexdigest()
    receipt = dict(plan_sha256=fingerprint, session_metadata_sha256=sha256(canonical(sessions)).hexdigest(),
                   split_sha256={role: sha256(canonical(value)).hexdigest() for role, value in split.items()},
                   replay_inputs_sha256=replay_sha, reviewed_prompt_counts=counts, structural_checks=validated)
    if syllable_reviews:
        receipt["syllable_review"] = {}
        for role, rows in syllable_rows.items():
            if rows:
                name = f"{role}-syllables.jsonl"
                data = b"".join(canonical(row) + b"\n" for row in rows)
                corpus.publish_summary(output / name, data)
                receipt["syllable_review"][role] = dict(recordings=len(rows), sha256=sha256(data).hexdigest())
    corpus.publish_summary(output / "receipt.json", canonical(receipt))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    planner = subcommands.add_parser("plan", help="Generate private capture and review sheets")
    planner.add_argument("--output", type=Path, required=True)
    planner.add_argument("--participants", type=int, default=12)
    planner.add_argument("--holdout", type=int, default=4)
    planner.add_argument("--sessions", type=int, default=2)
    planner.add_argument("--repeats", type=int, default=2)
    planner.add_argument("--seed", type=int, default=271843)
    reviewer = subcommands.add_parser("intake", help="Verify captured audio and reviewed labels")
    reviewer.add_argument("--plan", type=Path, required=True)
    reviewer.add_argument("--audio-root", type=Path, required=True)
    reviewer.add_argument("--syllable-review", type=Path, help="Optional private PCM-bound syllable annotations")
    reviewer.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = write_plan(args) if args.action == "plan" else intake(args)
    except (OSError, EOFError, ValueError, TypeError, KeyError, wave.Error, csv.Error):
        print("error: invalid paired capture input, incomplete review, or unavailable output", file=sys.stderr)
        return 2
    print(canonical(result).decode())
    return 0


if __name__ == "__main__":
    sys.exit(main())
