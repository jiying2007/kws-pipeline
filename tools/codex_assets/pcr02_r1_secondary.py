"""Strict folded host replay with optional FP32 WO score updates behind a rival."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

if __package__:
    from . import pcr02_r1_voice as v, pcr02_r1_room_transfer as t
    from . import pcr02_r1_longpair as lp, pcr02_r1_soak as soak
else:
    import pcr02_r1_voice as v
    import pcr02_r1_room_transfer as t
    import pcr02_r1_longpair as lp
    import pcr02_r1_soak as soak

a = v.a
LATE_FIT = "bdb62446dfa948874438d688f702b7e00005148dd1688ba5bda7962712865603"
RAW_XIAO = "201c9cfd3e58853efd24baec59b5247559bd0cd552d69eac45ab03421d7cea6a"
WO = "1fa9d74607e2b49fa2a1aad63ac593be07749d429074a2830a97d519b26dad41"


def split(cases, train):
    seen = {p for _, _, _, p in train}
    for group, i, w, p, verdict in cases:
        if group in ("train", "scene-derived"):
            continue
        if p in seen:
            raise ValueError("Training or evaluation overlap")
        seen.add(p)
        yield group, i, w, p, verdict


def get_row(raw, delta):
    if sha256(delta).hexdigest() != WO:
        raise ValueError("WO residual drift")
    bias = 88 + 390474*4 + 2601*140 + 4 + 2601*8 + 2093*4
    original = struct.unpack("<140f", raw[-560:]) + struct.unpack_from("<f", raw, bias)
    return struct.pack("<141f", *(x+y for x, y in zip(original, struct.unpack("<141d", delta[1128:]))))


def counters(stderr, samples):
    rows = [line.split()[1:] for line in stderr.splitlines() if line.startswith(b"WO_STRICT ")]
    if len(rows) != 1:
        raise ValueError("Missing or duplicate study marker")
    frames, eligible, changed = map(int, rows[0])
    if frames != (samples-720)//480 + 1 or not 0 <= changed <= eligible <= frames:
        raise ValueError("Invalid study counters")
    return Counter(frames=frames, eligible=eligible, changed=changed)


def partition(events, lengths):
    groups, offset, i = [], 0, 0
    for n in lengths:
        part = []
        while i < len(events) and events[i][2] <= offset+n:
            word, begin, end = events[i]
            if not 0 <= begin <= end or end <= offset:
                raise ValueError("Unordered event")
            part.append((word, begin-offset, end-offset))
            i += 1
        groups.append(part)
        offset += n
    if i != len(events):
        raise ValueError("Unassigned event")
    return groups


def compare(args, row, cases):
    pcm = b"".join(c[-1] for c in cases)
    lengths = [len(c[-1])//2 for c in cases]
    def replay(path, mode=None, header=b"", model=t.FOLDED):
        ids, proc = a.run(path, pcm, mode, header, expected_model=model)
        if t.identity(proc) != (model, t.PACK):
            raise ValueError("Unexpected frontend")
        return t.bounds(proc, ids), proc
    before, ref = replay(args.baseline)
    if row is None:
        model = LATE_FIT if getattr(args, "late_fit", False) else t.FOLDED
        after, _ = replay(args.study, model=RAW_XIAO if getattr(args, "raw_xiao", False) else model)
        return Counter(), list(zip(partition(before, lengths), partition(after, lengths)))
    if len(cases) > 1 or cases[0][0] == "reference":
        same, control = replay(args.study, "--control")
        if (same != before or ref.stdout != control.stdout or
                counters(control.stderr, sum(lengths))["eligible"]):
            raise ValueError("Unmatched control")
    after, proc = replay(args.study, "--secondary", row)
    stats = counters(proc.stderr, sum(lengths))
    return stats, list(zip(partition(before, lengths), partition(after, lengths)))


def continuous(args, row, negatives, probes):
    data, targets = soak.assemble(negatives, probes)
    samples = len(data)//2
    report = dict(samples=samples, sha256=sha256(data).hexdigest())
    def run(enabled):
        cmd = [args.study, "--secondary"] if enabled else [args.baseline]
        payload = row + data if enabled else data
        proc = subprocess.run(cmd, input=payload, capture_output=True, check=True, timeout=900)
        if t.identity(proc) != (t.FOLDED, t.PACK):
            raise ValueError("Unexpected long replay identity")
        result = soak.score(proc, samples, targets)
        if enabled:
            result["work"] = counters(proc.stderr, samples)
            if not result["work"]["changed"]:
                raise ValueError("Inactive WO study")
        return result
    with ThreadPoolExecutor(2) as pool:
        report["base"], report["candidate"] = pool.map(run, (False, True))
    return report


def context_checks(baseline, batch):
    def replay(data):
        ids, proc = a.run(baseline, data, expected_model=t.FOLDED)
        if t.identity(proc) != (t.FOLDED, t.PACK):
            raise ValueError("Unexpected context frontend")
        return t.bounds(proc, ids)
    data = b"".join(c[-1] for c in batch)
    lengths = [len(c[-1])//2 for c in batch]
    groups = partition(replay(data), lengths)
    start, records = 0, []
    for (name, key, w, clip), events, n in zip(batch, groups, lengths):
        if not w and events:
            # Keep both the 480-sample frame and 640-sample feed grid.
            phase = start % 1920
            def local(pad):
                parts = partition(replay(bytes(2*pad) + clip + bytes(32000)),
                                  [pad, n, 16000])
                return parts[1]
            records.append(dict(name=name, key=key, events=events, phase=phase,
                                aligned=local(phase+96000), reset=local(0)))
        start += n
    return records


def phase_scan(baseline, clip):
    def check(shift):
        lead = 96000 + shift
        data = bytes(2*lead) + clip + bytes(32000)
        ids, proc = a.run(baseline, data, expected_model=t.FOLDED)
        if t.identity(proc) != (t.FOLDED, t.PACK):
            raise ValueError("Unexpected phase frontend")
        parts = partition(t.bounds(proc, ids), [lead, len(clip)//2, 16000])
        if parts[0] or parts[2]:
            raise ValueError("Event outside phase clip")
        return [w for w, _, _ in parts[1]]
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(check, range(480)))
    return [[i, ids] for i, ids in enumerate(rows) if ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "study"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--raw-xiao", action="store_true",
                       help="Compare varied baseline with unconstrained XIAO-only fit")
    modes.add_argument("--late-fit", action="store_true",
                       help="Compare varied baseline with pinned reflected-room fit")
    modes.add_argument("--decoder", action="store_true",
                       help="Compare ordinary TRACE decoders without classifier changes")
    modes.add_argument("--context", action="store_true",
                       help="Check baseline negative events against phase-aligned silence")
    modes.add_argument("--phase", action="store_true",
                       help="Scan 480 sample offsets for two known negative controls")
    modes.add_argument("--long", action="store_true",
                        help="Replay uninterrupted HI-MIA-CW negative and mixed far streams")
    args = parser.parse_args()
    train_row = not (args.context or args.phase or args.decoder or args.late_fit or args.raw_xiao)
    if train_row:
        if not args.model or not args.probe:
            parser.error("Classifier study requires --model and --probe")
        raw = a.verified(args.model, a.MODEL)
    train, test, _ = v.sources(args.root)
    clean, _ = a.load(args.root)
    sources = list(split(t.sources(clean, a.reviewed(args.root)), train))
    if len(sources) != 62 or sys.byteorder != "little":
        raise ValueError("Unexpected sources or host")
    fit, scenes = v.schedule(train, test, 1)
    fit = v.focus_motor(train, fit)
    jobs = {(g, i, w, verdict, rep): (p, t.scene_seed(p, rep), v.FIXED)
            for rep in (0, 1) for g, i, w, p, verdict in sources}
    jobs["reference"] = scenes[0, "motor", 1]
    if len(set(job[1] for job in jobs.values())) != len(jobs):
        raise ValueError("Seed collision")
    def hashes():
        return [sha256(path.read_bytes()).hexdigest() if path else None
                for path in (args.probe, args.baseline, args.study)]
    if (args.decoder or args.late_fit or args.raw_xiao) and hashes()[1] == hashes()[2]:
        parser.error("Decoder comparison requires two distinct binaries")
    report = dict(dry_run=args.dry_run, binaries=hashes(), sources=len(sources),
                  planned_transfer=len(sources)*12, splice=1200)
    if args.phase:
        report = dict(dry_run=args.dry_run, baseline=hashes()[1], cases=2, shifts=480)
        if not args.dry_run:
            near = v.render(jobs["near-words", 5, 0, "accepted", 1])
            splice = v.full_controls(args.root, train)[64+2][2]
            report["near"] = phase_scan(args.baseline, a.padded(near))
            report["splice"] = phase_scan(args.baseline, a.padded(splice))
            if hashes()[1] != report["baseline"]:
                raise ValueError("Binary drift")
        print(json.dumps(report, sort_keys=True))
        return
    if args.long:
        jobs = {}
        negatives = lp.negatives(args.root)
        plans, _ = lp.plans(clean, a.load(args.root)[1]["far_motor"])
        report = dict(dry_run=args.dry_run, binaries=hashes(), negatives=len(negatives),
                      insertions=len(plans["far"]))
    if args.dry_run:
        print(json.dumps(report))
        return
    with ProcessPoolExecutor(4) as pool:
        views = dict(zip(fit, pool.map(v.render, fit.values()))) if train_row else {}
        clips = dict(zip(jobs, pool.map(v.render, jobs.values())))
    if set(views.values()) & set(clips.values()):
        raise ValueError("Augmented overlap")
    row = None
    if train_row:
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        indices = tuple(i for i, *_ in train)
        weights, _ = v.train_heads(torch, raw, args.probe, train, {"full": indices}, views,
                                   ("varied", "focused"))
        row = get_row(raw, v.single_rows(weights[indices, "varied"], weights[indices, "focused"])["wo"])
        report["row_sha256"] = sha256(row).hexdigest()
    if args.long:
        report["negative"] = continuous(args, row, negatives, [])
        report["far"] = continuous(args, row, negatives, plans["far"])
        if hashes() != report["binaries"]:
            raise ValueError("Binary drift")
        print(json.dumps(report, sort_keys=True))
        return
    cases = [("reference", (), 2, a.padded(clips.pop("reference")))]
    for ms in range(0, 30, 5):
        for (group, i, w, verdict, rep), clip in clips.items():
            cases.append((verdict, (group, i, rep, ms), w, a.padded(clip, ms)))
    splices = v.full_controls(args.root, train)[64:]
    for ms in range(30):
        for i, (name, w, clip) in enumerate(splices):
            cases.append((name, (i, ms), w, a.padded(clip, ms)))
    report["pcm_sha256"] = sha256(b"".join(sha256(c[-1]).digest() for c in cases)).hexdigest()
    def batches():
        for case in cases:
            yield "reset", [case]
        for i in range(0, len(cases), 32):
            yield "stream", cases[i:i+32]
    if args.context:
        with ThreadPoolExecutor(4) as pool:
            chunks = (batch for mode, batch in batches() if mode == "stream")
            results = pool.map(lambda b: context_checks(args.baseline, b), chunks)
            report["context"] = [r for rows in results for r in rows]
        if hashes() != report["binaries"]:
            raise ValueError("Binary drift")
        print(json.dumps(report, sort_keys=True))
        return
    totals, counts, changes = defaultdict(Counter), defaultdict(Counter), []
    def run(item):
        mode, batch = item
        return mode, batch, compare(args, row, batch)
    with ThreadPoolExecutor(4) as pool:
        for mode, batch, (stats, pairs) in pool.map(run, batches()):
            counts[mode].update(stats)
            for (name, key, w, _), (old, new) in zip(batch, pairs):
                group = f"{mode}/{name}/{w}"
                totals[group].update(t.metrics(w, old, new))
                if old != new:
                    changes.append([group, key, old, new])
    if hashes() != report["binaries"] or (train_row and not all(c["changed"] for c in counts.values())):
        raise ValueError("Binary drift or inactive intervention")
    if args.late_fit or args.raw_xiao:
        report["models"] = [t.FOLDED, RAW_XIAO if args.raw_xiao else LATE_FIT]
    elif args.decoder:
        report["decoder"] = True
    else:
        report["frames"] = counts
    print(json.dumps(dict(report, totals=totals, changes=changes), sort_keys=True))


if __name__ == "__main__":
    main()
