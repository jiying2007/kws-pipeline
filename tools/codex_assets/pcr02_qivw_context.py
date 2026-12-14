"""Pair identical, precomposed development clips across EOF contexts. Offline only."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import pcr02_qivw_pair as pair
    from . import pcr02_r1_tail as trace
else:
    import pcr02_qivw_pair as pair
    import pcr02_r1_tail as trace

N = 280 * 32  # PCM16LE, 16 kHz


def prepare(cases):
    suffixes = [(i, pcm[:N]) for i, (label, pcm) in enumerate(cases.values()) if not label]
    if not suffixes or any(len(x) != N or not any(x) for _, x in suffixes):
        raise ValueError("Need non-silent 280 ms prefixes")
    clips, index = {}, {}

    def add(group, source, tail, label, data):
        key = sha256(data).hexdigest()
        if key in clips:
            raise ValueError("Duplicate composed PCM")
        clips[key] = label, data
        index[key] = group, source, tail

    for i, part in suffixes:
        add("alone", i, i, 0, part)
    for i, (label, pcm) in enumerate(cases.values()):
        add("raw", i, None, label, pcm)
        add("silence", i, None, label, pcm + bytes(N))
        for j, part in suffixes:
            add("context", i, j, label, pcm + part)
    return clips, index


def impulse_scan(exe, cases, source):
    """Vary exactly one PCM count. Keep this diagnostic out of the paired protocol."""
    if not 0 <= source < len(cases):
        raise ValueError("Source outside development set")
    binary = sha256(exe.read_bytes()).hexdigest()
    pcm = list(cases.values())[source][1]

    def check(job):
        audio, offset, sign = job
        tail = bytearray(N)
        if sign:
            tail[2*offset:2*offset+2] = sign.to_bytes(2, "little", signed=True)
        return pair.replay(exe, audio + tail)

    with ThreadPoolExecutor(4) as pool:
        controls = pool.map(check, ((audio, 320, sign) for _, audio in cases.values()
                                    for sign in (0, 1, -1)))
        rows = [tuple(next(controls) for _ in range(3)) for _ in cases]
        baseline = rows[source][0]
        offsets = pool.map(check, ((pcm, i, 1) for i in range(N//2)))
        spans = []
        for i, ids in enumerate(offsets):
            if i == 320 and ids != rows[source][1]:
                raise ValueError("Non-repeatable control")
            if ids != baseline:
                if spans and spans[-1][1] == i - 1 and spans[-1][2] == ids:
                    spans[-1][1] = i
                else:
                    spans.append([i, i, ids])
    if binary != sha256(exe.read_bytes()).hexdigest():
        raise ValueError("Replay changed")
    return dict(source=source, pcm_sha256=sha256(pcm).hexdigest(), replay_sha256=binary,
                samples=N//2, baseline=baseline, changed_inclusive=spans,
                controls_320=[(i, *row) for i, row in enumerate(rows) if not row[0] == row[1] == row[2]])


def review_labels(root, cases):
    if __package__:
        from .pcr02_r1_paths import reviewed
    else:
        from pcr02_r1_paths import reviewed
    labels = {}
    for _, _, label, pcm, verdict in reviewed(root):
        key = sha256(pcm).hexdigest()
        if key not in cases:
            continue
        if (cases[key] != (label, pcm) or verdict not in ("accepted", "rejected")
                or labels.setdefault(key, verdict) != verdict):
            raise ValueError("Conflicting ASR review")
    if cases.keys() != labels.keys():
        raise ValueError("Incomplete ASR review")
    return [labels[k] for k in cases]


def summarize(clips, index, observed, vendor=None, reviews=None):
    if (clips.keys() != index.keys() or clips.keys() != observed.keys()
            or (vendor is not None and vendor.keys() != clips.keys())):
        raise ValueError("Incomplete context comparison")
    groups, matrix = defaultdict(list), defaultdict(dict)
    strata = defaultdict(list)
    for key, (label, _) in clips.items():
        group, source, tail = index[key]
        outcome = pair.classify(label, observed[key])
        other = pair.classify(label, vendor[key]) if vendor is not None else None
        groups[group, label].append((label, outcome, other))
        if group != "alone":
            matrix[source][group, tail] = (outcome, other)
            if reviews is not None:
                strata[group, label, reviews[source]].append((label, outcome, other))
    report = dict(vendor_comparison=vendor is not None, groups=[
        dict(group=g, label=y, **pair.summarize(rows))
        for (g, y), rows in sorted(groups.items())])
    if reviews is not None:
        report["by_source_review"] = [
            dict(group=g, label=y, review=v, **pair.summarize(rows))
            for (g, y, v), rows in sorted(strata.items())]
    for col, engine in enumerate(("r1", "qivw") if vendor is not None else ("r1",)):
        changes = []
        for source, row in sorted(matrix.items()):
            raw = row["raw", None][col]
            quiet = row["silence", None][col]
            context = {j: vals[col] for (g, j), vals in row.items() if g == "context"}
            if raw != quiet or any(v != raw for v in context.values()) or raw not in ("hit", "negative_clear"):
                changes.append(dict(source=source, raw=raw, silence=quiet, context=Counter(context.values()),
                                    differs_from_silence=[j for j, v in context.items() if v != quiet]))
        report[engine + "_exceptions"] = changes
    return report


def boundary_stats(clips, index, events):
    by_case = {index[key]: row for key, row in events.items()}
    counts = Counter()
    callbacks = Counter()
    for key, (group, source, _) in index.items():
        if group not in ("context", "silence"):
            continue
        stop = (len(clips[key][1]) - N) // 2
        original = by_case["raw", source, None]
        row = events[key]
        if [e[:3] for e in row if e[2] <= stop] != [e[:3] for e in original]:
            raise ValueError("Future audio changed an earlier decision")
        if group == "context":
            quiet = by_case["silence", source, None]
            counts["changed_vs_silence"] += int(row != quiet)
            counts["ids_changed"] += int([e[0] for e in row] != [e[0] for e in quiet])
            counts["delivery_changed_same_ids"] += int(
                [e[0] for e in row] == [e[0] for e in quiet] and
                [e[3] for e in row] != [e[3] for e in quiet])
            for _, start, end, callback in row:
                if start > stop:
                    counts["starts_in_suffix"] += 1
                elif end > stop:
                    callbacks[callback - stop] += 1
    return dict(counts, crossing_delivery_samples=callbacks)


def evaluate(exe, clips, index, vendor=None, boundaries=False, reviews=None):
    binary = sha256(exe.read_bytes()).hexdigest()
    with ThreadPoolExecutor(4) as pool:
        decode = trace.decode if boundaries else pair.replay
        outputs = dict(zip(clips, pool.map(lambda case: decode(exe, case[1]), clips.values())))
    ids = {k: [e[0] for e in row] for k, row in outputs.items()} if boundaries else outputs
    result = summarize(clips, index, ids, vendor, reviews)
    if boundaries:
        result["r1_boundaries"] = boundary_stats(clips, index, outputs)
    if binary != sha256(exe.read_bytes()).hexdigest():
        raise ValueError("Replay changed")
    return dict(result, replay_sha256=binary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reviews", action="store_true",
                        help="Also group by the original source ASR review without excluding any clip")
    parser.add_argument("--boundaries", action="store_true",
                        help="Require a TRACE replay and measure R1 delivery relative to original EOF")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--candidate-only", action="store_true")
    mode.add_argument("--impulse-source", type=int, metavar="INDEX",
                      help="R1 only. Sweep a single +1 sample over the silent suffix")
    args = parser.parse_args()
    if args.impulse_source is not None:
        if args.reference or args.boundaries or args.reviews or not args.replay:
            parser.error("Impulse scan requires only --root, --replay and --impulse-source")
        print(json.dumps(impulse_scan(args.replay, pair.inputs(args.root), args.impulse_source)))
        return
    if args.reference and (args.plan or args.candidate_only):
        parser.error("Incompatible reference mode")
    cases = pair.inputs(args.root)
    clips, index = prepare(cases)
    reviews = review_labels(args.root, cases) if args.reviews else None
    if len(clips) != 1818:
        raise ValueError("Unexpected context matrix")
    if args.plan:
        for key, (_, pcm) in clips.items():
            print(json.dumps(pair.identity(key, pcm), sort_keys=True))
        return
    vendor = None
    if args.reference:
        with args.reference.open(encoding="utf-8") as f:
            vendor = pair.read_vendor(f, clips)
    report = dict(clips=len(clips), ordered_sha256=sha256("".join(clips).encode()).hexdigest(),
                  vendor_rows_checked=vendor is not None, inference=not args.dry_run)
    if not args.dry_run:
        if not args.replay or (vendor is None and not args.candidate_only):
            parser.error("Supply --replay and either --reference or --candidate-only")
        report.update(evaluate(args.replay.resolve(), clips, index, vendor, args.boundaries, reviews))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
