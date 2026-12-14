"""Measure event replay CPU on ordered speech, silent gaps and digital silence."""
import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

if __package__:
    from . import pcr02_arm_replay as arm, pcr02_qivw_pair as pair
else:
    import pcr02_arm_replay as arm
    import pcr02_qivw_pair as pair


def samples(pcm):
    if len(pcm) % 2 or len(pcm) < 800:
        raise ValueError("Need at least one PCM16 frame")
    data = array("h", pcm)
    if sys.byteorder == "big":
        data.byteswap()
    return data


def counts(pcm):
    data = samples(pcm)
    total = silent = single = 0
    for i in range(0, len(data)-399, 160):
        total += 1
        energy = 0
        for j in range(i, i+400):
            energy += abs(data[j])
            if energy > 1:
                break
        silent += energy == 0
        single += energy == 1
    return dict(frames=total, zero=silent, unit=single)


def affected_offsets(pcm):
    # The clean clip is surrounded by more than 400 zero samples.
    # A window containing a single unit must exclude both nonzero neighbours.
    data = samples(pcm)
    previous = last = -401
    phases = set()
    for i in range(len(data)+1):
        if i < len(data) and not data[i]:
            continue
        if last >= 0 and abs(data[last]) == 1:
            following = i if i < len(data) else i + 400
            for start in range(max(previous+1, last-399), min(last+1, following-399)):
                phases.add(-start % 160)
        previous, last = last, i
    return [n for n in range(480) if n % 160 in phases]


def audit(paths, clips):
    jobs = [(i, n) for i, (_, pcm) in enumerate(clips) for n in affected_offsets(pcm)]
    if not jobs:
        raise ValueError("Missing single-count control frames")

    def compare(job):
        i, n = job
        label, audio = clips[i]
        pcm = bytes(19200 + n*2) + audio + bytes(8000)
        a, b = [measure(path, pcm)[0] for path in paths]
        if a[0] != b[0]:
            raise ValueError("Model or pack changed")
        if a != b:
            def outcome(result):
                return pair.classify(label, [json.loads(line)["keyword_id"]
                                             for line in result[1].splitlines()])
            return i, n, label, outcome(a), outcome(b), a[2], b[2]

    with ThreadPoolExecutor(4) as pool:
        changes = [row for row in pool.map(compare, jobs) if row is not None]
    return dict(sources=len(set(i for i, _ in jobs)), trials=len(jobs), changes=changes)


def measure(program, pcm):
    run = subprocess.run([program, "--delivery"], input=pcm, capture_output=True,
                         timeout=180, check=True)
    ids, ends = arm.observed_delivery(run, len(pcm)//2)
    stats, = (line for line in run.stderr.splitlines() if line.startswith(b"bytes="))
    cpu, = re.findall(rb"\bcpu_ns=(\d+)\b", stats)
    bounds = [line for line in run.stderr.splitlines() if line.startswith(b"R1_BOUNDS ")]
    if len(ids) != len(bounds) or not int(cpu):
        raise ValueError("Need TRACE replay with measured process CPU")
    return (arm.identity(run), run.stdout, ends, bounds), int(cpu)


def benchmark(paths, pcm, cycles):
    times = [[], []]
    expected = None
    for idx in (0, 1, 1, 0)*cycles:
        actual, ns = measure(paths[idx], pcm)
        if expected is None:
            expected = actual
        if actual != expected:
            raise ValueError("Model, events, boundaries or deliveries changed")
        times[idx].append(ns)
    return dict(model=expected[0][0], pack=expected[0][1], events=len(expected[2]),
                cpu_ns=times, median_ratio=median(times[1])/median(times[0]))


def business_cases(clips):
    for index, offsets in ((9, (229, 230, 231)), (35, (79,))):
        for n in offsets:
            yield f"edge_{index}_{n}", bytes(19200+2*n) + clips[index] + bytes(8000)
    for n in (None, 174, 175, 396, 397, 488, 489, 555, 556):
        tail = bytearray(8960)
        if n is not None:
            tail[n*2] = 1
        yield f"pulse_{n}", clips[61] + tail
    for index in (2, 11, 12, 15, 17, 18, 22, 63):
        yield f"suffix_{index}", clips[61] + clips[index][:8960]
    yield "silence", bytes(32000*10)
    yield "speech", b"".join(clips)
    yield "gaps", b"".join(x + bytes(32000) for x in clips)


def business(paths, driver, cases, dry_run):
    if __package__:
        from . import pcr02_pending_native as native
    else:
        import pcr02_pending_native as native
    report = {}
    for name, pcm in cases:
        entry = dict(samples=len(pcm)//2, pcm_sha256=sha256(pcm).hexdigest())
        if not dry_run:
            before, after = [native.delivery(path, pcm) for path in paths]
            if before[1] != after[1] or before[0].stdout != after[0].stdout:
                raise ValueError(f"Host replay changed on {name}")
            events = after[1]
            if name.startswith("edge_9_") and events != [(1, 40)]:
                raise ValueError("Missing K1 onset control at block 40")
            if name == "edge_35_79" and events != [(2, 37)]:
                raise ValueError("Missing K2 onset control at block 37")
            if name in ("speech", "gaps") and {w for w, _ in events} != {1, 2}:
                raise ValueError("Missing keyword controls")
            if name == "silence" and events:
                raise ValueError("Digital silence triggered")
            native.native(driver, pcm, events)
            entry.update(events=events)
        report[name] = entry
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "baseline", "candidate"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--cycles", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--audit", action="store_true",
                        help="Compare only phases exposing a single-count frame on development130")
    parser.add_argument("--adapter", type=Path, help="Compare ARM business callback blocks serially")
    for flag in ("qemu-arm", "rootfs", "arm-lib"):
        parser.add_argument("--"+flag, type=Path)
    args = parser.parse_args()
    paths = args.baseline.resolve(), args.candidate.resolve()
    targets = [*paths]
    runtime = args.qemu_arm, args.rootfs, args.arm_lib
    if args.adapter:
        if args.audit or not all(runtime):
            parser.error("ARM callback check requires --qemu-arm, --rootfs, --arm-lib without --audit")
        if __package__:
            from .pcr02_native_host import native_command
        else:
            from pcr02_native_host import native_command
        driver = native_command(args.adapter, *runtime)
        targets.extend((driver[-1], driver[0]))
    elif any(runtime):
        parser.error("ARM paths require --adapter")
    def digests():
        return [sha256(path.read_bytes()).hexdigest() for path in targets]
    binaries = digests()
    if binaries[0] == binaries[1]:
        parser.error("Expected two distinct binaries")
    if args.audit:
        cases = arm.development_clips(args.root)
        digest = sha256(b"".join(sha256(pcm).digest() for _, pcm in cases)).hexdigest()
        report = dict(binaries=binaries, dry_run=args.dry_run, sources_sha256=digest)
        if not args.dry_run:
            report.update(audit(paths, cases))
        if digests() != binaries:
            raise ValueError("Replay changed")
        print(json.dumps(report))
        return
    clips = [pcm for _, pcm in pair.inputs(args.root).values()]
    if args.adapter:
        rows = business(paths, driver, business_cases(clips), args.dry_run)
        if digests() != binaries:
            raise ValueError("Replay, adapter or emulator changed")
        print(json.dumps(dict(binaries=binaries, dry_run=args.dry_run, cases=rows)))
        return
    speech = b"".join(clips)
    groups = {}
    for name, pcm in (("speech", speech), ("gaps", b"".join(x + bytes(32000) for x in clips)),
                      ("silence", bytes(len(speech)))):
        entry = dict(samples=len(pcm)//2, pcm_sha256=sha256(pcm).hexdigest(), **counts(pcm))
        if not args.dry_run:
            entry.update(benchmark(paths, pcm, args.cycles))
            if (entry["events"] == 0) != (name == "silence"):
                raise ValueError("Unexpected event coverage")
        groups[name] = entry
    if digests() != binaries:
        raise ValueError("Replay changed")
    print(json.dumps(dict(binaries=binaries, dry_run=args.dry_run, groups=groups)))


if __name__ == "__main__":
    main()
