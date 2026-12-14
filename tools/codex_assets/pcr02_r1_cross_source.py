"""Noncommercial cross-source development replay for both wake words."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_protected_row as rows
    from . import pcr02_r1_room_pack as pack
    from .pcr02_r1_paths import frames, greedy, reviewed
else:
    import pcr02_r1_protected_row as rows
    import pcr02_r1_room_pack as pack
    from pcr02_r1_paths import frames, greedy, reviewed

SOURCE = "7bc32617d632b8c932e7ff4f8addc93e576c39b304ab957366ca6ca413feec2c"


def sources(root):
    # Other Qwen voices (Eric and Uncle_Fu), Spark, VoxCPM and CosyVoice.
    # These are reused development inputs, not a blind speaker holdout.
    cases = [(i, k, pcm) for i, (_, _, k, pcm, verdict) in enumerate(reviewed(root))
             if (i in (6, 9, 12, 17) or 28 <= i < 64 or i >= 118) and verdict == "accepted"]
    digest = sha256(b"".join(bytes((i, k))+sha256(pcm).digest() for i, k, pcm in cases)).hexdigest()
    if digest != SOURCE or len({p for _, _, p in cases}) != 25:
        raise ValueError("Unexpected cross-source development set")
    return cases


def scenes(root, suffix_check=False):
    anchors, _ = pack.sources(root)
    prior = pack.seeds(anchors)
    used = set(prior)
    for gen in (pack.depth_seeds, pack.projection_seeds, pack.transfer_seeds,
                pack.constraint_seeds, pack.guard_seeds):
        used.update(gen(prior))
    seeds = [int.from_bytes(sha256(b"cross-source-167"+bytes([i])).digest()[:4], "big")
             for i in range(6)]
    if len(set(seeds)) != len(seeds) or used.intersection(seeds):
        raise ValueError("Repeated room")
    if suffix_check:
        used.update(seeds)
        seeds = [int.from_bytes(sha256(b"suffix-check-173"+bytes([i])).digest()[:4], "big")
                 for i in range(6)]
        if len(set(seeds)) != len(seeds) or used.intersection(seeds):
            raise ValueError("Repeated suffix room")
    return seeds


def outcome(label, words):
    if not words:
        return "miss" if label else "quiet"
    if not label:
        return "trigger"
    if words == [label]:
        return "hit"
    return "duplicate" if set(words) == {label} else "wrong"


def controls(job):
    seed, index, pcm = job
    views = pack.a.render(pcm, seed)
    return [(index, 2, view, pack.a.padded(views[view], ms))
            for ms in range(0, 30, 5) for view in ("direct", "room", "direct_motor", "room_motor")]


def shape(peaks):
    return "".join({1462: "X", 2093: "W"}.get(token, "-") for _, token in peaks)


def compare_paths(exe, clips, seeds, trace=None):
    """Change only the propagation path at the same offset and nominal SNR."""
    inputs = [(s, i, pcm) for s in seeds for i, k, pcm in clips if k == 2]
    with ProcessPoolExecutor(4) as pool:
        groups = list(pool.map(controls, inputs))
    jobs = [entry for group in groups for entry in group]
    digest = sha256(exe.read_bytes()).hexdigest()
    trace_digest = sha256(trace.read_bytes()).hexdigest() if trace else None
    model = rows.identity(rows.PHASE_GUARD)

    def check(job):
        pcm = job[-1]
        base, events = rows.early.clock.audit.replay(exe, model, pcm)
        pattern = None
        if trace:
            detailed, observed = rows.early.clock.audit.replay(trace, model, pcm)
            if (events != observed or base.stdout != detailed.stdout or
                    rows.early.trace(base) != rows.early.trace(detailed)):
                raise ValueError("Trace altered replay")
            pattern = shape(greedy(frames(detailed.stderr, len(pcm)//2)))
        return outcome(2, [k for k, _ in events]), pattern

    with ThreadPoolExecutor(4) as pool:
        results, patterns = zip(*pool.map(check, jobs))
    if digest != sha256(exe.read_bytes()).hexdigest():
        raise ValueError("Program changed during controls")
    report = dict(binary=digest, windows=len(jobs), pairs=paired(results),
                  inputs=sha256(b"".join(sha256(j[-1]).digest() for j in jobs)).hexdigest())
    if trace:
        if trace_digest != sha256(trace.read_bytes()).hexdigest():
            raise ValueError("Trace program changed")
        counts = defaultdict(Counter)
        for job, decision, pattern in zip(jobs, results, patterns):
            counts[job[2]+"/"+decision][pattern] += 1
        report.update(trace=trace_digest, patterns=counts)
    return report


def paired(results):
    if not results or len(results) % 4:
        raise ValueError("Incomplete propagation controls")
    names = ("direct", "room", "direct_motor", "room_motor")
    return {names[a]+"/"+names[b]: Counter(x+"/"+y for x, y in zip(results[a::4], results[b::4]))
            for a, b in ((0, 1), (2, 3), (0, 2), (1, 3))}


def evaluate(programs, jobs):
    audit = rows.early.clock.audit
    binaries = [sha256(path.read_bytes()).hexdigest() for path, _ in programs]
    if len(set(binaries)) != len(programs):
        raise ValueError("Repeated replay program")

    def check(job):
        i, k, scene, pcm = job
        deliveries = [audit.replay(exe, model, pcm)[1] for exe, model in programs]
        words = [[word for word, _ in events] for events in deliveries]
        return i, k, scene, [outcome(k, w) for w in words], deliveries, sha256(pcm).hexdigest()

    summary = defaultdict(Counter)
    differences = []
    with ThreadPoolExecutor(4) as pool:
        for i, k, scene, result, events, key in pool.map(check, jobs):
            for group in (f"K{k}", f"{scene}/K{k}", f"source/{i}/K{k}"):
                summary[group]["/".join(result)] += 1
            if any(e != events[0] for e in events[1:]):
                differences.append([i, k, scene, key, events])
    if binaries != [sha256(path.read_bytes()).hexdigest() for path, _ in programs]:
        raise ValueError("Program changed during replay")
    return dict(binaries=binaries, outcomes=summary, changes=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New private directory for the independent v3 plan")
    for name in ("baseline", "phase-fit", "phase-guard"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--clean", action="store_true", help="Use the same six offsets without room rendering")
    parser.add_argument("--alternate", action="store_true", help="Use first six guard seeds on the cross-source set")
    parser.add_argument("--suffix-check", action="store_true", help="Six new rooms for the suffix projection")
    parser.add_argument("--k2-controls", action="store_true",
                        help="Run only G with direct and reflected paths at matched SNR")
    parser.add_argument("--trace", type=Path, help="Check K2 controls against a G peak trace build")
    args = parser.parse_args()
    if args.suffix_check and (args.alternate or args.clean or args.k2_controls):
        parser.error("--suffix-check requires a separate room comparison")
    if args.alternate and (args.clean or args.k2_controls):
        parser.error("--alternate requires the room comparison")
    if args.trace and not args.k2_controls:
        parser.error("--trace requires --k2-controls")
    if args.k2_controls:
        if args.clean or args.output or args.baseline or args.phase_fit or not args.phase_guard:
            parser.error("--k2-controls requires --phase-guard alone with --root")
        clips, seeds = sources(args.root), scenes(args.root)
        report = dict(source=SOURCE, dry_run=args.dry_run,
                      planned=24*len(seeds)*sum(k == 2 for _, k, _ in clips))
        if not args.dry_run:
            report.update(compare_paths(args.phase_guard.resolve(strict=True), clips, seeds,
                                        args.trace.resolve(strict=True) if args.trace else None))
        print(json.dumps(report, sort_keys=True))
        return
    paths = [args.baseline, args.phase_fit, args.phase_guard]
    if any(paths) != all(paths) or not (args.output or all(paths)):
        parser.error("Supply --output or all three replay programs")
    if args.output and (args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir()):
        parser.error("Expected unused private path")
    clips = sources(args.root)
    seeds = [] if args.clean else scenes(args.root, args.suffix_check)
    if args.alternate:
        alternate = pack.guard_seeds(pack.seeds(pack.sources(args.root)[0]))[:6]
        if set(seeds).intersection(alternate):
            raise ValueError("Repeated cross-source seeds")
        seeds = alternate
    inputs = [(seed, k, pcm) for seed in seeds for _, k, pcm in clips]
    report = dict(planned=6*len(clips) if args.clean else 12*len(inputs), source=SOURCE, dry_run=args.dry_run)
    if args.suffix_check:
        report["suffix_check"] = True
    if not args.dry_run:
        if args.clean:
            batches = [(k, [pack.a.padded(pcm, ms) for ms in range(0, 30, 5)]) for _, k, pcm in clips]
        else:
            with ProcessPoolExecutor(4) as pool:
                batches = list(pool.map(pack.render, inputs))
        jobs = []
        for index, (k, waves) in enumerate(batches):
            i, label, _ = clips[index % len(clips)]
            if k != label or len(waves) != (6 if args.clean else 12):
                raise ValueError("Unexpected rendered data")
            jobs.extend((i, k, "clean" if args.clean else "room" if j < 6 else "motor", pcm)
                        for j, pcm in enumerate(waves))
        if len({sha256(job[-1]).digest() for job in jobs}) != report["planned"]:
            raise ValueError("Unexpected window coverage")
        if args.output:
            report.update(pack.package(args.output, batches, len(jobs), dual=True, feed_only=True))
        if all(paths):
            models = [rows.early.pack.PACK, rows.identity(rows.PHASE_FIT), rows.identity(rows.PHASE_GUARD)]
            report.update(evaluate([(p.resolve(strict=True), m) for p, m in zip(paths, models)], jobs))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
