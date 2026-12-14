"""Evaluate bounded K1 wait policies offline on a fixed host decoder trace."""
import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_r1_paths import reviewed
    from .pcr02_r1_six_peaks import (controls, development_clips, load, frames, greedy,
                                      FOLDED, PACK, bounds, identity)
    from .pcr02_field_pair import observed_delivery
else:
    from pcr02_r1_paths import reviewed
    from pcr02_r1_six_peaks import (controls, development_clips, load, frames, greedy,
                                     FOLDED, PACK, bounds, identity)
    from pcr02_field_pair import observed_delivery


def rotate(groups, count, offset):
    """Keep speaker and target fixed, require disjoint selected interference clips."""
    out = {}
    seen = set()
    for speaker, names in groups.items():
        for shift in range(max(4, offset+1)):
            chosen = [names[(i * len(names) // (count + 1) + shift) % len(names)]
                      for i in range(1, count + 1)]
            if seen.intersection(chosen) or len(set(chosen)) != count:
                raise ValueError("Overlapping interference selection")
            seen.update(chosen)
        out[speaker] = names[offset:] + names[:offset]
    return out


def prefix(first, end, pos, ids):
    """Return only exact K1 peak positions available at the decision point."""
    j = bisect_right(pos, end)
    if (j < 4 or pos[j-4] != first or pos[j-1] != end or
            ids[j-4:j] != [1027, 1401, 1462, 2093]):
        return None
    return pos[j-4:j]


def eligible(points):
    return points[2]-points[1] >= 7*480 and points[3]-points[2] <= 6*480


def evidence(points, rows):
    """Use only four onset logits and intervals. No suffix or label access."""
    indices = [(p-720)//480 for p in points]
    if any(i < 0 or p != 720+480*i for p, i in zip(points, indices)):
        raise ValueError("Invalid onset grid")
    margins = []
    for i, token in zip(indices, (1027, 1401, 1462, 2093)):
        row = rows[i]
        margins.append(row[token] - max(x for k, x in row.items() if k != token))
    a, b, c, d = indices
    return [b-a, c-b, d-c] + [round(x, 2) for x in margins]


def screen(features):
    """Development cutoffs fixed on offset zero. Only select for further observation."""
    a, b, c, ni, hao, xiao, wo = features
    return b >= 7 and c <= 6 and max(a, b) >= 9 and ni >= 6 and min(hao, xiao, wo) >= 2


def wide_gap(points):
    a, b, c, _ = points
    return eligible(points) and max(b-a, c-b) >= 11*480


def profile(events, peaks, targets, rows):
    pos = [p for p, _ in peaks]
    ids = [k for _, k in peaks]
    result = []
    for word, first, end in events:
        if word != 1:
            continue
        points = prefix(first, end, pos, ids)
        if points is None or not eligible(points):
            continue
        features = evidence(points, rows)
        # Labels and later peaks are used exclusively for offline scoring.
        choice, when, onset = decide(first, end, pos, ids, True)
        kind = "hit" if hits([(word, first, end)], targets) else "extra"
        if kind == "extra" and choice == 2 and hits([(choice, onset, when)], targets):
            kind = "recoverable"
        result.append([kind, *features])
    return result


def decide(first, end, pos, ids, selective):
    """At most nine frames to start XIAO and fourteen to finish WO."""
    points = prefix(first, end, pos, ids)
    if points is None or (selective and not eligible(points)):
        return 1, end, first
    j = bisect_right(pos, end)
    for step, (token, limit) in enumerate(((1462, 9), (2093, 14))):
        deadline = end + 480*limit
        if j+step >= len(pos) or pos[j+step] > deadline:
            return 1, deadline, first
        if ids[j+step] != token:
            return 1, pos[j+step], first
    return 2, pos[j+1], pos[j-2]


def hits(events, targets):
    starts = [s for _, s, _ in targets]
    found = set()
    for word, first, end in events:
        i = bisect_right(starts, first-1)-1
        if i >= 0:
            label, _, stop = targets[i]
            if word == label and first <= stop and end <= stop + 4800:
                found.add(i)
    return found


def simulate(events, deliveries, peaks, targets, samples, selective, screen_rows=None, *, timing_only=False):
    if len(events) != len(deliveries):
        raise ValueError("Missing input progress")
    pos = [p for p, _ in peaks]
    ids = [k for _, k in peaks]
    if pos != sorted(set(pos)):
        raise ValueError("Unordered peaks")
    baseline = hits(events, targets)
    updated, delays = [], Counter()
    changes, conflicts, unfinished = 0, 0, 0
    for i, ((word, first, end), delivery) in enumerate(zip(events, deliveries)):
        if word != 1:
            updated.append((word, first, end))
            continue
        if screen_rows is not None or timing_only:
            points = prefix(first, end, pos, ids)
            observe = points is not None and (
                wide_gap(points) if timing_only else screen(evidence(points, screen_rows)))
            if not observe:
                updated.append((word, first, end))
                if hits([(word, first, end)], targets):
                    delays[0] += 1
                continue
        choice, when, onset = decide(first, end, pos, ids, selective)
        if when > samples:
            unfinished += 1
            choice, when, onset = 1, samples, first
        if i+1 < len(events) and events[i+1][2] <= when:
            conflicts += 1
        available = min(samples, (when+639)//640*640)
        delay = max(0, available-delivery)
        if hits([(word, first, end)], targets):
            delays[delay] += 1
        changes += int(choice != word)
        updated.append((choice, onset, when if choice == 2 else end))
    after = hits(updated, targets)
    return dict(baseline=len(baseline), extras=len(events)-len(baseline),
                changed=changes, gained=sorted(after-baseline), lost=sorted(baseline-after),
                conflicts=conflicts, unfinished=unfinished, k1_delay_samples=dict(delays))


def shifted(groups, pcm, probes, ms):
    """Keep target position, frame phase and slot length fixed across shifts."""
    pad = 9600
    delta = ms*16
    if abs(delta) > pad:
        raise ValueError("Out of range")
    voices = [(w, bytes(2*pad) + clip + bytes(2*pad)) for w, clip in probes]
    chosen = {names[i*len(names)//(len(probes)+1)]
              for names in groups.values() for i in range(1, len(probes)+1)}
    interference = {key: bytes(2*(pad+delta)) + pcm[key] + bytes(2*(pad-delta))
                    for key in chosen}
    data, targets = controls(groups, interference, voices, True)
    return data, [(w, start+pad, stop-pad) for w, start, stop in targets]


def consecutive(probes):
    data, targets = bytearray(), []
    for first, left in probes:
        if first != 1:
            continue
        for second, right in probes:
            if second != 2:
                continue
            for label, clip in ((first, left), (second, right)):
                start = len(data)//2
                data.extend(clip)
                targets.append((label, start, len(data)//2))
            data.extend(bytes(16000))
    return data, targets


def pending_inputs(data, targets):
    """Cut at the first WO block end, silencing the preceding window."""
    if sha256(data).hexdigest() != "2091e743af17fc923247d7b45aa30e95dfdaf218a79491872871f13511763374":
        raise ValueError("Expected original mixed controls")
    for i, end in ((115, 4168560), (189, 6888240), (609, 22590480)):
        origin = targets[i-1][1] // 1920 * 1920
        start = targets[i][1]
        stop = (end+639)//640*640
        if not origin < start < end <= stop < targets[i+1][1]:
            raise ValueError("Bad pending interval")
        yield i, bytes(2*(start-origin)) + data[2*start:2*stop]


def actual(targets, before, after):
    original, prior_progress = before
    current, progress = after
    if len(original) != len(prior_progress) or len(current) != len(progress):
        raise ValueError("Missing callback progress")
    a, b = hits(original, targets), hits(current, targets)
    prior = dict(zip(original, prior_progress))
    if len(prior) != len(original) or len(set(current)) != len(current):
        raise ValueError("Duplicate callback")
    same = Counter()
    for event, sample in zip(current, progress):
        if event in prior and event[0] == 1 and hits([event], targets):
            same[sample-prior[event]] += 1
    return dict(original=len(a), candidate=len(b), extras=[len(original)-len(a), len(current)-len(b)],
                gained=sorted(b-a), lost=sorted(a-b), k1_delta_samples=dict(same),
                removed=sorted(set(original)-set(current)), added=sorted(set(current)-set(original)))


def split_reviews(probes, reviews, targets, original, candidate):
    """Only for the repeated development probe order, never consecutive pairs."""
    if not probes or len(targets) % len(probes) or not targets:
        raise ValueError("Incomplete target cycles")
    rows = [(k, x, verdict) for _, _, k, x, verdict in reviews if k]
    if [(k, x) for k, x, _ in rows] != probes or len({x for _, x in probes}) != len(probes):
        raise ValueError("Review audio or order mismatch")
    before, after = hits(original, targets), hits(candidate, targets)
    result = {}
    for j, (word, _, _) in enumerate(targets):
        source = j % len(rows)
        label, _, verdict = rows[source]
        if word != label or verdict not in ("accepted", "rejected"):
            raise ValueError("Unknown review or target order")
        row = result.setdefault(verdict, dict(windows=0, sources=set(), before=0, after=0,
                                               gained_sources=set(), lost_sources=set()))
        row["sources"].add(source)
        row["windows"] += 1
        row["before"] += j in before
        row["after"] += j in after
        if (j in before) != (j in after):
            row["gained_sources" if j in after else "lost_sources"].add(source)
    for row in result.values():
        row["sources"] = len(row["sources"])
        for key in ("gained_sources", "lost_sources"):
            row[key] = sorted(row[key])
    return result


def phase_lead(data, targets, ms):
    """Translate the entire stream, preserving relative interference timing."""
    samples = 16 * ms
    return bytes(2*samples) + data, [(w, a+samples, b+samples) for w, a, b in targets]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--offset", type=int, choices=range(6), default=0)
    parser.add_argument("--lead-ms", type=int, choices=range(0, 120, 10), default=0,
                        help="Prepend silence once to both TRACE inputs, shifting all labels")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--clean", action="store_true")
    mode.add_argument("--consecutive", action="store_true", help="All immediate K1 then K2 pairs")
    mode.add_argument("--shift-ms", type=int, choices=(-600, -300, 0, 300, 600),
                      help="Shift interference relative to the fixed padded target")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--profile", action="store_true", help="Include causal peak features for selective K1")
    parser.add_argument("--candidate", type=Path, help="Compare two actual TRACE replays without simulation")
    parser.add_argument("--review-split", action="store_true",
                        help="Separate ASR review verdicts and identify repeated development sources")
    parser.add_argument("--probe", type=Path, help="Also test the pending SDK lifecycle on three truncated inputs")
    args = parser.parse_args()
    if args.review_split and (not args.candidate or args.consecutive):
        parser.error("--review-split requires --candidate and single-word targets")
    if args.probe and (not args.candidate or args.clean or args.offset or args.consecutive
                       or args.lead_ms or args.shift_ms is not None):
        parser.error("--probe requires --candidate with original mixed controls")
    if args.lead_ms and not args.candidate:
        parser.error("--lead-ms requires --candidate")
    exe = args.replay.resolve()
    binary = sha256(exe.read_bytes()).hexdigest()
    if args.candidate:
        if args.profile:
            parser.error("Use --profile separately from --candidate")
        candidate = args.candidate.resolve()
        digest = sha256(candidate.read_bytes()).hexdigest()
        if digest == binary:
            parser.error("Expected different builds")
    probes = [(w, x) for w, x in development_clips(args.root) if w]
    if args.consecutive:
        if args.offset:
            parser.error("No interference offsets for consecutive probes")
        data, targets = consecutive(probes)
    else:
        groups, pcm = load(args.root / "himia-hardneg-20260928")
        selected = rotate(groups, len(probes), args.offset)
        if args.shift_ms is None:
            data, targets = controls(selected, pcm, probes, not args.clean)
        else:
            data, targets = shifted(selected, pcm, probes, args.shift_ms)
    if args.lead_ms:
        data, targets = phase_lead(data, targets, args.lead_ms)
    report = dict(binary=binary, offset=args.offset, clean=args.clean,
                  consecutive=args.consecutive, shift_ms=args.shift_ms,
                  pcm=sha256(data).hexdigest(), samples=len(data)//2)
    if args.lead_ms:
        report["lead_ms"] = args.lead_ms
    if args.candidate:
        report["candidate"] = digest
        if args.review_split:
            reviews = list(reviewed(args.root))
            if args.dry_run:
                report["review_inputs"] = {k: (v["sources"], v["windows"]) for k, v in
                                           split_reviews(probes, reviews, targets, [], []).items()}
        if args.probe:
            probe = args.probe.resolve()
            report["probe"] = sha256(probe.read_bytes()).hexdigest()
            report["cuts"] = {}
            for i, clip in pending_inputs(data, targets):
                row = dict(pcm=sha256(clip).hexdigest())
                if not args.dry_run:
                    result = subprocess.run([probe], input=clip, capture_output=True, check=True, timeout=60)
                    if not result.stdout.startswith(b"pending lifecycle ok state_bytes="):
                        raise ValueError("Incomplete lifecycle probe")
                    row["state_bytes"] = int(result.stdout.split(b"=")[1])
                report["cuts"][i] = row
            if sha256(probe.read_bytes()).hexdigest() != report["probe"]:
                raise ValueError("Changed lifecycle probe")
        if not args.dry_run:
            pairs = []
            for program, expected in ((exe, binary), (candidate, digest)):
                proc = subprocess.run([program, "--delivery"], input=data, capture_output=True,
                                      check=True, timeout=600)
                words, deliveries = observed_delivery(proc, len(data)//2)
                if identity(proc) != (FOLDED, PACK) or sha256(program.read_bytes()).hexdigest() != expected:
                    raise ValueError("Changed replay, model or pack")
                pairs.append((bounds(proc, words), deliveries))
            report["actual"] = actual(targets, *pairs)
            if args.review_split:
                report["by_review"] = split_reviews(probes, reviews, targets, pairs[0][0], pairs[1][0])
    elif not args.dry_run:
        proc = subprocess.run([exe, "--delivery"], input=data, capture_output=True,
                              check=True, timeout=600)
        words, deliveries = observed_delivery(proc, len(data)//2)
        if identity(proc) != (FOLDED, PACK) or sha256(exe.read_bytes()).hexdigest() != binary:
            raise ValueError("Changed replay, model or pack")
        events = bounds(proc, words)
        rows = frames(proc.stderr, len(data)//2)
        peaks = [(720 + 480*i, k) for i, k in greedy(rows)]
        if args.profile:
            report["profile"] = profile(events, peaks, targets, rows)
            report["screened"] = simulate(events, deliveries, peaks, targets, len(data)//2, True, rows)
            report["wide_gap"] = simulate(events, deliveries, peaks, targets, len(data)//2, True,
                                          timing_only=True)
        report["events"] = sha256(proc.stdout).hexdigest()
        for name in ("all_exact", "selective"):
            report[name] = simulate(events, deliveries, peaks, targets, len(data)//2, name == "selective")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
