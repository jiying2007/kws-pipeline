"""Paired long-gap diagnostic on development clips only. No device or vendor calls."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import subprocess

if __package__:
    from . import pcr02_r1_slow as slow
    from .pcr02_r1_slow_retry import parse
    from .pcr02_r1_tempo import development_clips, transform
else:
    import pcr02_r1_slow as slow
    from pcr02_r1_slow_retry import parse
    from pcr02_r1_tempo import development_clips, transform


def score(command, pcm, extended, gap23=False, weak=False, paired=False):
    flags = ["--long-gap"] if extended else []
    if gap23:
        flags.append("--retry-gap23")
    if weak:
        flags.append("--weak-wo")
    if paired:
        flags.append("--paired-slow")
    run = subprocess.run([*command, "--warm", "--balanced", "--trace-peaks", *flags],
                         input=pcm, check=True, capture_output=True, timeout=60)
    rows = run.stdout.decode("ascii").splitlines()
    hits = [tuple(map(int, row.split()[1:])) for row in rows if row.startswith("HIT ")]
    added, costs = parse(run.stdout.decode("ascii"), len(pcm)//2, hits)
    peaks = []
    for line in run.stderr.decode("ascii").splitlines():
        stream, frame, token = line.split()
        if stream not in ("MAIN", "FAST") or int(token) not in range(1, 6):
            raise ValueError("Invalid peak")
        if stream == "MAIN":
            peaks.append((int(frame), int(token)))
    return hits, added, peaks, len(costs)


def compare(command, job, gap23=False, weak=False, paired=False):
    index, label, rate, offset, audio = job
    pcm = bytes(offset*32) + audio + bytes(32000)
    primary, old, peaks, before = score(command, pcm, gap23, weak, paired)
    current, new, trace, after = score(command, pcm, True, gap23, weak, paired)
    if primary != current or peaks != trace:
        raise ValueError("Primary events or peaks changed")
    expected = [label] if label else []
    a, b = ([w for w, _ in sorted(primary + extra, key=lambda v: v[1])] for extra in (old, new))
    result = Counter(cases=1, correct_before=int(a == expected), correct_after=int(b == expected),
                     attempts_before=before, attempts_after=after, changed=int(old != new),
                     extra_or_wrong=int(bool(b) and b != expected))
    if not primary and not new:
        result["no_retry" if not after else "retry_rejected"] += 1
    return (index, rate, offset), result, (a, b) if old != new else None


def audit_joins(command, args):
    subset = slow.sources(args.root)
    if args.joins == "ninety":
        subset = [(i, transform(pcm, 90, args.ffmpeg), verdict)
                  for i, pcm, verdict in subset if verdict == "accepted"]
    pairs = slow.joins(subset, args.ffmpeg if args.joins == "slow" else None)
    if args.join_focus:
        audio = next(pcm for key, pcm in pairs if key == (43, 7, 0))
        pairs = (((43, 7, offset), bytes(offset*32) + audio) for offset in range(30))
    digest = sha256()
    totals, changes = {}, []

    def run(item):
        key, pcm = item
        if args.dry_run:
            return key, sha256(pcm).digest(), Counter(cases=1), None
        primary, old, peaks, before = score(command, pcm, True, args.weak_wo, args.paired_slow)
        current, new, trace, after = score(command, pcm, True, True, args.weak_wo, args.paired_slow)
        if primary != current or peaks != trace:
            raise ValueError("Primary path changed during join")
        counts = Counter(cases=1, primary_events=len(primary), attempts_before=before,
                         attempts_after=after, added_before=len(old), added_after=len(new))
        return key, sha256(pcm).digest(), counts, (old, new) if old != new else None

    with ThreadPoolExecutor(4) as pool:
        while batch := list(islice(pairs, 48)):
            for key, fingerprint, counts, change in pool.map(run, batch):
                digest.update(fingerprint)
                totals.setdefault("phase" if args.join_focus else key[2], Counter()).update(counts)
                if change:
                    changes.append([key, *change])
    expected = {"phase": 30} if args.join_focus else {0: 702, 300: 702, 600: 702}
    if {k: v["cases"] for k, v in totals.items()} != expected:
        raise ValueError("Incomplete pairs")
    return dict(comparison=args.comparison, joins=args.joins, input=digest.hexdigest(),
                groups=totals, changes=changes, join_focus=args.join_focus)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "retry"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, default=Path("/usr/bin/ffmpeg"))
    parser.add_argument("--qemu", type=Path)
    parser.add_argument("--rootfs", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--focus", action="store_true", help="All 30 phases for positive 43")
    mode.add_argument("--tempo-chain", action="store_true",
                      help="Stress all clips with successive 90/90, 90/80 and 80/80 percent tempo changes")
    mode.add_argument("--joins", choices=("original", "ninety", "slow"),
                      help="Cross-source halves at original, 90%% or 80%% speed, with 0/300/600 ms gaps")
    parser.add_argument("--retry-gap23", action="store_true",
                        help="Hold the extended trigger fixed and vary only the exact retry decoder")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--paired-slow", action="store_true",
                        help="Compare paired long intervals against the weak WO experiment")
    parser.add_argument("--weak-wo", action="store_true",
                        help="Compare provisional WO against hard peaks with fixed 23-frame retry")
    parser.add_argument("--join-focus", action="store_true",
                        help="Use 30 initial offsets on 43 + 7 at 90%% speed with no inserted gap")
    args = parser.parse_args()
    if args.paired_slow:
        args.retry_gap23 = args.weak_wo = True
    args.comparison = ("paired_slow" if args.paired_slow else "weak_wo" if args.weak_wo
                       else "retry22_vs_23" if args.retry_gap23 else "trigger")
    if args.weak_wo and not args.retry_gap23:
        parser.error("--weak-wo requires --retry-gap23")
    if args.join_focus and args.joins != "ninety":
        parser.error("--join-focus requires --joins ninety")
    if bool(args.qemu) != bool(args.rootfs):
        parser.error("Pair --qemu and --rootfs")
    command = [args.retry.resolve(strict=True)]
    if args.qemu:
        command = [args.qemu.resolve(strict=True), "-cpu", "max", "-L",
                   args.rootfs.resolve(strict=True), *command]
    if args.joins:
        if not args.retry_gap23:
            parser.error("--joins requires --retry-gap23")
        binary = sha256(command[-1].read_bytes()).hexdigest()
        report = audit_joins(command, args)
        if binary != sha256(command[-1].read_bytes()).hexdigest():
            raise ValueError("Changed program")
        print(json.dumps(dict(report, program=binary), sort_keys=True))
        return
    clips = development_clips(args.root)
    focus = [i for i, (word, _) in enumerate(clips) if word][43]
    if sha256(clips[focus][1]).hexdigest() != "6ceda4e0018711f493b70008f1cd17797f4a528f3e3a7a1997fe229454af8b07":
        raise ValueError("Changed positive 43")
    jobs = []
    speeds = ((90, 90), (90, 80), (80, 80)) if args.tempo_chain else ((None,), (90,), (80,))
    for i, (word, pcm) in enumerate(clips):
        if args.focus and i != focus:
            continue
        for steps in speeds:
            sample, rate = pcm, 100
            for step in steps:
                sample = transform(sample, step, args.ffmpeg.resolve(strict=True))
                rate = rate * (step or 100) // 100
            for offset in range(0, 30, 1 if args.focus else 10):
                jobs.append((i, word, rate, offset, sample))
    digest = sha256()
    for i, word, rate, offset, audio in jobs:
        digest.update(bytes((i, word, rate, offset)) + sha256(audio).digest())
    binary = sha256(command[-1].read_bytes()).hexdigest()
    report = dict(program=binary, input=digest.hexdigest(), jobs=len(jobs), groups={}, changes=[],
                  comparison=args.comparison, tempo_chain=args.tempo_chain)
    if not args.dry_run:
        with ThreadPoolExecutor(max_workers=3) as pool:
            for job, (key, counts, change) in zip(jobs, pool.map(
                    lambda j: compare(command, j, args.retry_gap23, args.weak_wo, args.paired_slow), jobs)):
                report["groups"].setdefault(f"K{job[1]}-{job[2]}", Counter()).update(counts)
                if change:
                    report["changes"].append([key, change])
        if binary != sha256(command[-1].read_bytes()).hexdigest():
            raise ValueError("Changed program")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
