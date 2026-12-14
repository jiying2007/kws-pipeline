"""Compare standalone rolling-window spectra with the offline K2 trace study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import subprocess

if __package__:
    from . import pcr02_r1_repeat_tail as tail
else:
    import pcr02_r1_repeat_tail as tail


def record(audio, first, second):
    if not 9600 <= first < second <= len(audio)//2:
        raise ValueError("Truncated window")
    return struct.pack("<II", first, second) + audio[:2*second]


def reference(exe, item):
    name, audio = item
    result = subprocess.run([exe, "--live-delivery"], input=audio, capture_output=True,
                            check=True, timeout=30)
    rows = [list(map(float, line.split()[2:])) for line in result.stderr.splitlines()
            if line.startswith(b"R1_PATH ")]
    if len(rows) != (len(audio)//2-720)//480+1:
        raise ValueError("Incomplete trace")
    sim, margin = tail.evidence(audio, rows)
    a, b, c = tail.anchors(rows)
    return name, sim, margin, record(audio, 720+480*(b+2), 720+480*(c+b-a+2))


def compare(command, data, cases, single):
    modes = ["", "--odd"] + (["--single"] if single else [])
    baseline = None
    for flag in modes:
        proc = subprocess.run(command + ([flag] if flag else []), input=data, check=True,
                              capture_output=True, timeout=600)
        if proc.stderr:
            raise ValueError("Unexpected native diagnostic: " + proc.stderr[:240].decode(errors="replace"))
        lines = proc.stdout.splitlines()
        state, tables = map(int, lines[0].split())
        values = [tuple(map(float, row.split())) for row in lines[1:]]
        if len(values) != len(cases) or not all(
                len(v) == 2 and all(map(math.isfinite, v)) and v[1] >= 0 for v in values):
            raise ValueError("Invalid native scores")
        scores = [v[0] for v in values]
        if baseline is None:
            baseline = scores
            times = sorted(v[1] for v in values)
        elif baseline != scores:
            raise ValueError("Block-dependent score")
    limit, floor = tail.DEVELOPMENT_MINIMA
    errors = [abs(score-ref) for score, (_, ref, _) in zip(baseline, cases)]
    flips = [name for score, (name, ref, margin) in zip(baseline, cases)
             if margin >= floor and (score >= limit) != (ref >= limit)]
    return dict(state=state, tables=tables, modes=len(modes), maximum_error=max(errors),
                joint_changes=flips, median_us=times[len(times)//2],
                p99_us=times[math.ceil(.99*len(times))-1],
                scores=sha256(b"".join(struct.pack("<d", s) for s in baseline)).hexdigest())


def verify(results, arm):
    if any(item["joint_changes"] for item in results):
        raise ValueError("Native score changed the development decision")
    if arm and results[0]["scores"] != results[-1]["scores"]:
        raise ValueError("Host and ARM spectra scores differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "trace", "host"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--extra", type=Path, action="append", default=[])
    parser.add_argument("--arm", type=Path)
    parser.add_argument("--qemu", type=Path)
    parser.add_argument("--sysroot", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if any((args.arm, args.qemu, args.sysroot)) and not all((args.arm, args.qemu, args.sysroot)):
        parser.error("ARM requires --arm, --qemu and --sysroot together")
    commands = [[p.resolve(strict=True)] for p in [args.host] + args.extra]
    if args.arm:
        commands.append([args.qemu.resolve(strict=True), "-cpu", "max", "-L",
                         args.sysroot.resolve(strict=True), args.arm.resolve(strict=True)])
    trace = args.trace.resolve(strict=True)
    paths = [trace] + [c[-1] for c in commands]
    identities = [sha256(path.read_bytes()).hexdigest() for path in paths]
    clips = dict(tail.inputs(args.root))
    jobs = [(f"{k}/{i}", bytes(32*i)+audio) for k, audio in clips.items() for i in range(30)]
    jobs.extend(tail.human_tails(args.root, clips["original"]))
    if len(jobs) != 615:
        raise ValueError("Unexpected coverage")
    report = dict(executables=identities, cases=len(jobs))
    if not args.dry_run:
        data, cases = bytearray(), []
        with ThreadPoolExecutor(4) as pool:
            for name, sim, margin, payload in pool.map(lambda item: reference(trace, item), jobs):
                data.extend(payload)
                cases.append((name, sim, margin))
        report["input"] = sha256(data).hexdigest()
        report["results"] = [compare(c, data, cases, i == 0) for i, c in enumerate(commands)]
    if identities != [sha256(path.read_bytes()).hexdigest() for path in paths]:
        raise ValueError("Study binaries changed")
    print(json.dumps(report, sort_keys=True))
    if not args.dry_run:
        verify(report["results"], args.arm is not None)


if __name__ == "__main__":
    main()
