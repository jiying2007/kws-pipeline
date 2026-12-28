"""Stream isolated wake clips and continuous negative WAV files to R1 only.

Reference slots are imported offline from the independent QIVW protocol.
Each WAV is one uninterrupted session. Labels and provenance are caller declarations.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import wave

if __package__:
    from . import pcr02_qivw_pair as pair
else:
    import pcr02_qivw_pair as pair


def _read_pcm(path, sink=None):
    digest = hashlib.sha256()
    with wave.open(str(path), "rb") as audio:
        samples = audio.getnframes()
        if not samples or audio.getparams()[:3] != (1, 2, 16000) or audio.getcomptype() != "NONE":
            raise ValueError("Expected nonempty 16 kHz mono PCM16 WAV")
        remaining = samples
        while remaining:
            n = min(640 * 64, remaining)
            data = audio.readframes(n)
            if len(data) != n * 2:
                raise ValueError("Truncated WAV")
            digest.update(data)
            if sink is not None and sink.write(data) != len(data):
                raise ValueError("Short PCM write")
            remaining -= n
        if audio.readframes(1):
            raise ValueError("Partial PCM frame")
    return digest.hexdigest(), samples


def stream(path, expected, sink=None):
    key, samples = _read_pcm(path, sink)
    if key != expected:
        raise ValueError("PCM digest mismatch")
    return samples


def folder_inputs(root):
    """Directory names declare provenance. Never infer labels from file names."""
    labels = {"k1": 1, "k2": 2, "negative": 0, "ambient": 0}
    root = root.resolve(strict=True)
    cases = {}
    for folder in sorted(root.iterdir()):
        if folder.is_symlink() or not folder.is_dir() or folder.name not in labels:
            raise ValueError("Expected only directories k1, k2, negative or ambient")
        kind = "natural_negative" if folder.name == "ambient" else "human_clip"
        files = sorted(folder.iterdir())
        if not files:
            raise ValueError("Remove empty groups from the input directory")
        for path in files:
            if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".wav":
                raise ValueError("Expected direct WAV files only")
            key, samples = _read_pcm(path)
            if key in cases:
                raise ValueError("Duplicate PCM")
            cases[key] = (kind, labels[folder.name], path, samples)
    if not cases:
        raise ValueError("No input groups")
    return cases


def stream_targets(rows, samples):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected at least one stream target")
    result = []
    previous = 0
    for row in rows:
        if not isinstance(row, list) or len(row) != 3 or any(type(x) is not int for x in row):
            raise ValueError("Expected [word, start, end] in samples")
        word, start, end = row
        if word not in (1, 2) or not previous <= start < end <= samples:
            raise ValueError("Invalid or overlapping stream targets")
        result.append((word, start, end))
        previous = end
    return tuple(result)


def inputs(root, lines, *, mixed=False):
    root = root.resolve(strict=True)
    cases = {}
    for line in lines:
        row = json.loads(line, object_pairs_hook=pair.unique_keys)
        field = "targets" if mixed else "label"
        if not isinstance(row, dict) or set(row) != {"wav", "pcm_sha256", "kind", field}:
            raise ValueError("Unexpected manifest fields")
        kind, label = row["kind"], row[field]
        allowed = {"human_clip": (0, 1, 2), "natural_negative": (0,), "development": (0, 1, 2)}
        if mixed:
            if kind not in ("human_stream", "development_stream"):
                raise ValueError("Expected a mixed recording")
        elif kind not in allowed or type(label) is not int or label not in allowed[kind]:
            raise ValueError("Unexpected label or source")
        relative = Path(row["wav"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Relative WAV path required")
        path = (root / relative).resolve(strict=True)
        if root not in path.parents or not path.is_file() or path.suffix.lower() != ".wav":
            raise ValueError("Expected regular WAV inside root")
        key = row["pcm_sha256"]
        if key in cases:
            raise ValueError("Duplicate PCM")
        samples = stream(path, key)
        cases[key] = (kind, stream_targets(label, samples) if mixed else label, path, samples)
    if not cases:
        raise ValueError("Empty manifest")
    return cases


def delivery_protocol(feed_only):
    if feed_only:
        return "qivw-pcr02-sdk-850-650-16k-mono-s16le-640-reset-no-tail-feed-only-v3"
    return "qivw-pcr02-sdk-850-650-16k-mono-s16le-640-reset-no-tail-delivery-v2"


def delivery_identity(key, samples, feed_only=False):
    item = pair.sample_identity(key, samples)
    item["protocol"] = delivery_protocol(feed_only)
    return item


def validate_delivery(ends, count, samples, *, step=False, packet_samples=None):
    quantum = packet_samples if packet_samples is not None else (80 if step else 640)
    if (type(quantum) is not int or quantum <= 0 or not isinstance(ends, list) or len(ends) != count or
            any(type(n) is not int or not 0 < n <= samples or
                (n != samples and n % quantum) for n in ends) or ends != sorted(ends)):
        raise ValueError("Expected ordered callback input block ends")


def delivery_reference(lines, lengths, feed_only=False):
    normalized = []
    times = {}
    for line in lines:
        row = json.loads(line, object_pairs_hook=pair.unique_keys)
        if not isinstance(row, dict):
            raise ValueError("Expected delivery object")
        key = row.get("pcm_sha256")
        if not isinstance(key, str) or key not in lengths or key in times:
            raise ValueError("Unknown or duplicate delivery recording")
        ends = row.pop("delivery_samples", None)
        if row.get("protocol") != delivery_identity(key, lengths[key], feed_only)["protocol"]:
            raise ValueError("Expected delivery protocol")
        row["protocol"] = pair.PROTOCOL
        normalized.append(json.dumps(row))
        times[key] = ends
    # Share the strict slot, completion, identity and coverage checks with v1.
    ids = pair.read_reference(normalized, lengths)
    for key, words in ids.items():
        validate_delivery(times[key], len(words), lengths[key])
    return ids, times


def observed_delivery(result, samples, feed_mode=None):
    ids = pair.parse_samples(result, samples)
    lines = result.stderr.splitlines()
    markers = [line for line in lines if line.startswith(b"R1_FEED_ONLY")]
    expected = [] if feed_mode is None else [f"R1_FEED_ONLY {feed_mode} {samples}".encode()]
    if feed_mode not in (None, "block", "split", "step") or markers != expected:
        raise ValueError("Unexpected feed-only mode or sample count")
    complete = [line for line in lines if line.startswith(b"R1_DELIVERY_COMPLETE")]
    if complete != [f"R1_DELIVERY_COMPLETE {samples}".encode()]:
        raise ValueError("Missing delivery completion")
    if feed_mode:
        order = [line for line in lines if line.startswith((b"R1_FEED_ONLY", b"R1_DELIVERY"))]
        if order[-2:] != markers + complete:
            raise ValueError("Callback after feed-only boundary")
    events = [tuple(map(int, line.split()[1:])) for line in lines if line.startswith(b"R1_DELIVERY ")]
    if [word for word, _ in events] != ids:
        raise ValueError("Delivery event order mismatch")
    ends = [end for _, end in events]
    validate_delivery(ends, len(ids), samples, step=feed_mode == "step")
    for line, end in zip(result.stdout.splitlines(), ends):
        if json.loads(line)["end_sample"] > end:
            raise ValueError("Callback precedes input dependency")
    return ids, ends


def replay(program, path, key, samples, delivery=False, feed_only=False, *, with_identity=False):
    if feed_only and not delivery:
        raise ValueError("Feed-only requires delivery tracking")
    # Keep audio memory bounded and drain both output pipes during input.
    def write_pcm(out):
        with out:
            return stream(path, key, out)

    read_fd, write_fd = os.pipe()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with os.fdopen(read_fd, "rb") as source:
            writer = pool.submit(write_pcm, os.fdopen(write_fd, "wb"))
            flag = "--live-delivery" if feed_only else "--delivery"
            cmd = [program.resolve()] + ([flag] if delivery else [])
            result = subprocess.run(cmd, stdin=source, capture_output=True,
                                    timeout=30 + samples / 16000, check=True)
        if writer.result() != samples:
            raise ValueError("Changed sample count")
    events = (observed_delivery(result, samples, "block" if feed_only else None)
              if delivery else pair.parse_samples(result, samples))
    if not with_identity:
        return events
    if __package__:
        from .pcr02_arm_replay import identity
    else:
        from pcr02_arm_replay import identity
    return events, identity(result)


def evidence_digest(rows):
    data = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def cohort_digest(cases, speakers=None, marks=None, tags=None):
    # Bind speaker partitions without exposing aliases or depending on their spelling.
    groups = {}
    rows = []
    for key, (kind, label, _, samples) in sorted(cases.items()):
        group = groups.setdefault(speakers[key], len(groups)) if speakers is not None else None
        rows.append((key, kind, label, samples, group, marks.get(key) if marks else None))
    if tags is not None:
        return evidence_digest(["holdout-tags-v1", rows, sorted(tags.items())])
    return evidence_digest(rows)


def check_identity(current, expected):
    if expected is not None and current != expected:
        raise ValueError("Model or pack differs from expected replay identity")
    return current


def delivery_summary(cases, candidate, reference, observed, expected):
    # Same input, exactly one correct event on each side. No assumed word end.
    groups = {}
    for key, (kind, label, _, _) in cases.items():
        if not label:
            continue
        values = groups.setdefault((kind, label), [])
        if candidate[key] == reference[key] == [label]:
            values.append((observed[key][0] - expected[key][0]) / 16)
    return [dict(kind=kind, label=label, paired=len(values),
                 earlier=sum(x < 0 for x in values), same=values.count(0),
                 later=sum(x > 0 for x in values),
                 median_r1_minus_qivw_ms=median(values) if values else None)
            for (kind, label), values in sorted(groups.items())]


def word_ends(lines, cases):
    marks = {}
    for line in lines:
        row = json.loads(line, object_pairs_hook=pair.unique_keys)
        if not isinstance(row, dict) or set(row) != {"pcm_sha256", "word_end_sample"}:
            raise ValueError("Expected a PCM digest and exclusive word endpoint")
        key, end = row["pcm_sha256"], row["word_end_sample"]
        if (not isinstance(key, str) or key in marks or key not in cases or not cases[key][1]
                or type(end) is not int or not 0 < end <= cases[key][3]):
            raise ValueError("Invalid or duplicate positive annotation")
        marks[key] = end
    if not marks or marks.keys() != {k for k, row in cases.items() if row[1]}:
        raise ValueError("Annotate all positive clips")
    return marks


def endpoint_summary(cases, marks, events, deliveries):
    groups = {}
    for key, end in marks.items():
        kind, label, _, samples = cases[key]
        group = groups.setdefault((kind, label), dict(files=0, min_tail_ms=None,
                                                       outcomes=Counter(), offsets=[]))
        tail = (samples - end) / 16
        if group["files"] == 0 or tail < group["min_tail_ms"]:
            group["min_tail_ms"] = tail
        group["files"] += 1
        outcome = pair.classify(label, events[key])
        group["outcomes"][outcome] += 1
        if outcome == "hit":
            delivery, = deliveries[key]
            group["offsets"].append((delivery - end) / 16)
    output = []
    for (kind, label), group in sorted(groups.items()):
        offsets = group.pop("offsets")
        output.append(dict(kind=kind, label=label, **group,
                           before_word_end=sum(v < 0 for v in offsets),
                           median_offset_ms=median(offsets) if offsets else None,
                           max_offset_ms=max(offsets) if offsets else None))
    return output


def _delivery_slots(targets, ends):
    i = 0
    for end in ends:
        while i < len(targets) and targets[i][2] + 4800 < end:
            i += 1
        while i + 1 < len(targets) and targets[i+1][1] < end:
            i += 1
        yield i if i < len(targets) and end > targets[i][1] else None


def _match_stream(targets, words, ends, samples, *, packet_samples=None):
    if packet_samples is None:
        validate_delivery(ends, len(words), samples)
    else:
        validate_delivery(ends, len(words), samples, packet_samples=packet_samples)
    hits, extras, overlap = {}, Counter(), Counter()
    contested = set()
    for word, end, i in zip(words, ends, _delivery_slots(targets, ends)):
        if i is None:
            extras["outside"] += 1
            continue
        # This is a timing ambiguity, not proof of the acoustic source.
        if i and end <= targets[i-1][2] + 4800:
            prev, current = word == targets[i-1][0], word == targets[i][0]
            overlap["both" if prev and current else "previous_only" if prev else
                    "current_only" if current else "neither"] += 1
        if word != targets[i][0]:
            extras["wrong_word"] += 1
            contested.add(i)
        elif i in hits:
            extras["duplicate"] += 1
            contested.add(i)
        else:
            hits[i] = end
    return hits, extras, overlap, hits.keys() - contested


def match_stream(targets, words, ends, samples):
    """Assign each callback once. The next target cuts the 300 ms grace period."""
    hits, extras, overlap, _ = _match_stream(targets, words, ends, samples)
    return hits, extras, overlap


def mixed_summary(cases, candidate, observed, reference=None, expected=None):
    sides = {"r1": (candidate, observed)}
    if reference is not None:
        sides["qivw"] = (reference, expected)
    results = []
    for kind in sorted({row[0] for row in cases.values()}):
        extras = {s: Counter() for s in sides}
        overlap = {s: Counter() for s in sides}
        by_word = {}
        single_by_word = defaultdict(Counter)
        files = samples = 0
        for key, (source, targets, _, n) in cases.items():
            if source != kind:
                continue
            files += 1
            samples += n
            hits, singles = {}, {}
            for side, (words, ends) in sides.items():
                hits[side], extra, ambiguous, singles[side] = _match_stream(targets, words[key], ends[key], n)
                extras[side].update(extra)
                overlap[side].update(ambiguous)
            for i, (word, _, stop) in enumerate(targets):
                group = by_word.setdefault(word, dict(targets=0, clipped=0, **{s: [] for s in sides}))
                group["targets"] += 1
                limit = targets[i+1][1] if i+1 < len(targets) else n
                group["clipped"] += int(limit < stop + 4800)
                for side in sides:
                    if i in hits[side]:
                        group[side].append((hits[side][i] - stop) / 16)
                    single_by_word[word][side] += i in singles[side]
                if reference is not None:
                    common = group.setdefault("paired", [])
                    if i in hits["r1"] and i in hits["qivw"]:
                        common.append((hits["r1"][i] - hits["qivw"][i]) / 16)
                    single_by_word[word]["both"] += i in singles["r1"] and i in singles["qivw"]
        for word, group in by_word.items():
            strict = single_by_word[word]
            for side in sides:
                values = group[side]
                group[side] = dict(hits=len(values), misses=group["targets"] - len(values),
                                   single_hits=strict[side], single_misses=group["targets"] - strict[side],
                                   early=sum(v < 0 for v in values),
                                   median_offset_ms=median(values) if values else None,
                                   max_offset_ms=max(values, default=None))
            if reference is not None:
                diff = group.pop("paired")
                r, q = group["r1"]["hits"], group["qivw"]["hits"]
                group["pairs"] = dict(both=len(diff), r1_only=r-len(diff), qivw_only=q-len(diff),
                                      neither=group["targets"]-r-q+len(diff),
                                      median_r1_minus_qivw_ms=median(diff) if diff else None)
                r, q, both = strict["r1"], strict["qivw"], strict["both"]
                group["single_pairs"] = dict(both=both, r1_only=r-both, qivw_only=q-both,
                                             neither=group["targets"]-r-q+both)
        results.append(dict(kind=kind, files=files, samples=samples, by_word=by_word,
                            extras=extras, overlap_callbacks=overlap))
    return results


def summarize(cases, candidate, reference=None):
    groups = {}
    for key, (kind, label, _, samples) in cases.items():
        group = groups.setdefault((kind, label), dict(files=0, samples=0, r1=Counter(),
                                                       qivw=Counter(), pairs=Counter()))
        group["files"] += 1
        group["samples"] += samples
        r = pair.classify(label, candidate[key])
        group["r1"][r] += 1
        group["r1"]["events"] += len(candidate[key])
        if reference is not None:
            q = pair.classify(label, reference[key])
            group["qivw"][q] += 1
            group["qivw"]["events"] += len(reference[key])
            group["pairs"][q + "/" + r] += 1
    output = []
    for (kind, label), group in sorted(groups.items()):
        if reference is None:
            del group["qivw"], group["pairs"]
        if kind == "natural_negative":
            hours = group["samples"] / 57600000
            group["hours"] = hours
            for side in ("r1", "qivw"):
                if side in group:
                    group[side]["events_per_hour"] = group[side]["events"] / hours
        output.append(dict(kind=kind, label=label, **group))
    return output


def held_speakers(cases, lines):
    """Filter before plan generation. Keep opaque speaker keys out of reports."""
    roles, origins, speakers = {}, {}, {}
    for line in lines:
        row = json.loads(line, object_pairs_hook=pair.unique_keys)
        if not isinstance(row, dict) or set(row) != {"pcm_sha256", "source_sha256", "speaker", "split"}:
            raise ValueError("Unexpected speaker fields")
        key, source, speaker, role = (row[k] for k in ("pcm_sha256", "source_sha256", "speaker", "split"))
        if (not isinstance(key, str) or key not in cases or key in speakers or
                cases[key][0] not in ("human_clip", "development") or
                not isinstance(speaker, str) or not speaker or speaker.strip() != speaker or
                role not in ("train", "holdout") or not isinstance(source, str) or
                len(source) != 64 or any(ch not in "0123456789abcdef" for ch in source)):
            raise ValueError("Invalid speaker declaration")
        if roles.setdefault(speaker, role) != role:
            raise ValueError("Speaker occurs in both splits")
        if origins.setdefault(source, speaker) != speaker:
            raise ValueError("Shared source across speakers")
        speakers[key] = speaker
    if speakers.keys() != cases.keys() or set(roles.values()) != {"train", "holdout"}:
        raise ValueError("Incomplete speaker split")
    if any(key in speakers and speakers[key] != owner for key, owner in origins.items()):
        raise ValueError("Source assigned to another speaker")
    return {k: s for k, s in speakers.items() if roles[s] == "holdout"}


def speaker_summary(cases, speakers, events):
    """Give each speaker equal weight per label, keeping different kinds separate."""
    groups = {}
    for key, (kind, label, _, _) in cases.items():
        by_person = groups.setdefault((kind, label), {})
        counts = by_person.setdefault(speakers[key], [0, 0])
        counts[0] += int(events[key] == [label]) if label else int(bool(events[key]))
        counts[1] += 1
    output = []
    for (kind, label), people in sorted(groups.items()):
        rates = [hits/n for hits, n in people.values()]
        output.append(dict(kind=kind, label=label, speakers=len(people),
                           metric="hit_fraction" if label else "trigger_fraction",
                           mean=sum(rates)/len(rates), worst=min(rates) if label else max(rates)))
    return output


def paired_speakers(cases, speakers, candidate, reference):
    """Directional changes on identical clips. Never infer accent from speaker identity."""
    groups = {}
    for key, (kind, label, _, _) in cases.items():
        people = groups.setdefault((kind, label), {})
        counts = people.setdefault(speakers[key], [0, 0, 0])
        def success(words):
            return words == [label] if label else not words
        delta = int(success(candidate[key])) - int(success(reference[key]))
        counts[0] += delta > 0
        counts[1] += delta < 0
        counts[2] += 1
    output = []
    for (kind, label), people in sorted(groups.items()):
        changes = [(gain-loss)/n for gain, loss, n in people.values()]
        output.append(dict(kind=kind, label=label, speakers=len(people),
                           metric="correct_wake" if label else "no_trigger",
                           r1_only=sum(v[0] for v in people.values()),
                           qivw_only=sum(v[1] for v in people.values()),
                           speakers_improved=sum(v > 0 for v in changes),
                           speakers_regressed=sum(v < 0 for v in changes),
                           mean_delta=sum(changes)/len(changes), worst_delta=min(changes)))
    return output


def holdout_tags(cases, lines):
    """Read clip-level declarations only after speaker holdout selection."""
    tags = {}
    for line in lines:
        row = json.loads(line, object_pairs_hook=pair.unique_keys)
        if not isinstance(row, dict) or set(row) != {"pcm_sha256", "tag"}:
            raise ValueError("Expected PCM digest and holdout tag")
        key, tag = row["pcm_sha256"], row["tag"]
        if not isinstance(key, str) or key not in cases or key in tags:
            raise ValueError("Unknown or repeated holdout PCM")
        kind, label, _, _ = cases[key]
        allowed = ("standard", "accented", "unknown") if label else (
            "frequent", "rare", "challenge", "unknown")
        if kind != "human_clip" or tag not in allowed:
            raise ValueError("Expected human clip and label-appropriate tag")
        tags[key] = tag
    if tags.keys() != cases.keys():
        raise ValueError("Incomplete holdout tags")
    return tags


def by_speaker(cases, speakers, candidate, reference):
    report = {"r1": speaker_summary(cases, speakers, candidate)}
    if reference is not None:
        report["qivw"] = speaker_summary(cases, speakers, reference)
        report["paired"] = paired_speakers(cases, speakers, candidate, reference)
    return report


def tagged_results(cases, speakers, tags, candidate, reference=None):
    groups = {}
    for key, row in cases.items():
        groups.setdefault(tags[key], {})[key] = row
    return [dict(tag=tag, results=summarize(group, candidate, reference),
                 by_speaker=by_speaker(group, speakers, candidate, reference))
            for tag, group in sorted(groups.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--folders", action="store_true",
                        help="Declare human WAVs in k1, k2, negative and natural negative WAVs in ambient")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--expect-model", help="Require the reported R1 model SHA256")
    parser.add_argument("--expect-pack", help="Require the reported R1 pack SHA256")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--delivery", action="store_true", help="Use v2 callback block endpoints")
    parser.add_argument("--mixed", action="store_true", help="Score timed multi-word streams under v3")
    parser.add_argument("--feed-only", action="store_true", help="Use v3 delivery without end-of-file flush")
    parser.add_argument("--word-ends", type=Path, help="Local positive endpoint annotations for delivery")
    parser.add_argument("--speaker-split", type=Path, help="Local speaker declarations, evaluate holdout only")
    parser.add_argument("--holdout-tags", type=Path, help="Declared speech and negative groups for human holdout clips")
    modes = parser.add_mutually_exclusive_group()
    for flag in ("plan", "dry-run", "candidate-only"):
        modes.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    if args.holdout_tags and not args.speaker_split:
        parser.error("--holdout-tags requires --speaker-split")
    if args.mixed and (not args.feed_only or args.word_ends or args.speaker_split):
        parser.error("--mixed requires --delivery --feed-only and no clip annotations")
    pinned = None
    if args.expect_model is not None or args.expect_pack is not None:
        pinned = args.expect_model, args.expect_pack
        if (args.plan or args.dry_run or not args.replay or
                any(not s or len(s) != 64 or any(c not in "0123456789abcdef" for c in s)
                    for s in pinned)):
            parser.error("Both SHA256 pins require a real replay run")
    if args.feed_only and not args.delivery:
        parser.error("--feed-only requires --delivery")
    if args.reference and (args.candidate_only or args.plan):
        parser.error("Incompatible reference mode")
    if args.folders:
        if args.mixed:
            parser.error("--mixed requires a timed manifest")
        cases = folder_inputs(args.root)
    else:
        with args.manifest.open(encoding="utf-8") as f:
            cases = inputs(args.root, f, mixed=args.mixed)
    speakers = marks = None
    if args.speaker_split:
        with args.speaker_split.open(encoding="utf-8") as f:
            speakers = held_speakers(cases, f)
        cases = {k: row for k, row in cases.items() if k in speakers}
    tags = None
    if args.holdout_tags:
        with args.holdout_tags.open(encoding="utf-8") as f:
            tags = holdout_tags(cases, f)
    lengths = {key: row[3] for key, row in cases.items()}
    if args.word_ends:
        if not args.delivery or args.plan:
            parser.error("--word-ends requires --delivery outside plan mode")
        with args.word_ends.open(encoding="utf-8") as f:
            marks = word_ends(f, cases)
    if args.plan:
        for key, samples in sorted(lengths.items()):
            identity = (delivery_identity(key, samples, args.feed_only) if args.delivery
                        else pair.sample_identity(key, samples))
            print(json.dumps(identity, sort_keys=True))
        return
    protocol = delivery_protocol(args.feed_only) if args.delivery else pair.PROTOCOL
    cohort = cohort_digest(cases, speakers, marks, tags)
    reference = expected = None
    if args.reference:
        with args.reference.open(encoding="utf-8") as f:
            if args.delivery:
                reference, expected = delivery_reference(f, lengths, args.feed_only)
            else:
                reference = pair.read_reference(f, lengths)
    if args.dry_run:
        print(json.dumps(dict(files=len(cases), samples=sum(lengths.values()), inference=False,
                              cohort_sha256=cohort, protocol=protocol,
                              reference_checked=reference is not None)))
        return
    if not args.replay or (reference is None and not args.candidate_only):
        parser.error("Supply --replay and either --reference or --candidate-only")
    binary = hashlib.sha256(args.replay.read_bytes()).hexdigest()
    candidate, observed = {}, {}
    active = pinned
    for key, (_, _, path, n) in cases.items():
        value, current = replay(args.replay, path, key, n, args.delivery, args.feed_only, with_identity=True)
        active = check_identity(current, active)
        if args.delivery:
            candidate[key], observed[key] = value
        else:
            candidate[key] = value
    if binary != hashlib.sha256(args.replay.read_bytes()).hexdigest():
        raise ValueError("Replay changed")
    report = dict(replay_sha256=binary, vendor_comparison=reference is not None,
                  model_sha256=active[0], pack_sha256=active[1], identity_pinned=pinned is not None,
                  cohort_sha256=cohort, protocol=protocol,
                  candidate_events_sha256=evidence_digest([candidate, observed if args.delivery else None]),
                  results=(mixed_summary(cases, candidate, observed, reference, expected)
                           if args.mixed else summarize(cases, candidate, reference)))
    if args.mixed:
        report["scoring"] = "mixed-callback-next-start-cap-300ms-v1"
    if reference is not None:
        report.update(reference_events_sha256=evidence_digest([reference, expected]),
                      library_sha256=pair.LIBRARY, resource_sha256=pair.RESOURCE)
    if args.speaker_split:
        report["holdout_by_speaker"] = by_speaker(cases, speakers, candidate, reference)
    if tags is not None:
        report["holdout_by_tag"] = tagged_results(cases, speakers, tags, candidate, reference)
    if args.delivery:
        report["feed_only"] = args.feed_only
        report["delivery_events"] = sum(map(len, observed.values()))
        if args.word_ends:
            report["word_end_offsets"] = {"r1": endpoint_summary(cases, marks, candidate, observed)}
            if reference is not None:
                report["word_end_offsets"]["qivw"] = endpoint_summary(cases, marks, reference, expected)
        if reference is not None and not args.mixed:
            report["delivery_pairs"] = delivery_summary(cases, candidate, reference, observed, expected)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
