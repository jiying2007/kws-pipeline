"""Pair R1 40 ms feed costs with model work, callbacks and suppressed proposals."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_r1_partial import a, cases, FOLDED
    from .pcr02_arm_replay import identity, observed_delivery
    from .pcr02_r1_stream import development_clips
else:
    from pcr02_r1_partial import a, cases, FOLDED
    from pcr02_arm_replay import identity, observed_delivery
    from pcr02_r1_stream import development_clips


PACK = "49c42226c617fad81c5edb683a6332bdb82b52e37040f724eac23522a504db49"


def chain(root):
    pcm, start, tail = cases(root)[1]["0/240/90"]
    clip = list(a.load(root)[0].values())[0][1]
    chunks = [a.padded(pcm[:start]+bytes(i*2)+tail+clip) for i in range(16)]
    return b"".join(p + bytes(-len(p) % 3840) for p in chunks)


def frames(samples, width, hop):
    return max(0, 1 + (samples-width)//hop)


def validate(rows, size, deliveries):
    if size <= 0 or size % 2 or len(rows) != (size+1279)//1280:
        raise ValueError("Wrong block count")
    callbacks = Counter(deliveries)
    hits = 0
    for i, row in enumerate(rows):
        index, n, wall, cpu, count, mel, front_ns, body, body_ns, head, head_ns = row
        end = min(size, (i+1)*1280)//2
        hits += callbacks[end]
        def delta(width, hop):
            return frames(end, width, hop) - frames(i*640, width, hop)
        if (index != i or n != min(size-i*1280, 1280) or hits != count or min(row) < 0
                or mel != delta(400,160) or body != delta(720,480) or head != body
                or front_ns+body_ns+head_ns > wall):
            raise ValueError(f"Invalid block counters at {i}")
    if hits != len(deliveries):
        raise ValueError("Callback outside block boundary")


def check_stages(rows, stderr):
    stages = [line for line in stderr.splitlines() if line.startswith(b"R1_STAGE ")]
    expected = []
    for i, col in enumerate((5, 7, 9)):
        calls = sum(row[col] for row in rows)
        ns = sum(row[col+1] for row in rows)
        expected.append(f"R1_STAGE {i} calls={calls} wall_ns={ns}".encode())
    if stages != expected:
        raise ValueError("Stage totals disagree with blocks")


def summary(rows):
    def pct(col, rank):
        return sorted(r[col] for r in rows)[(len(rows)*rank-1)//100]
    return dict(blocks=len(rows), cpu_p50=pct(3,50), cpu_p99=pct(3,99), wall_p99=pct(2,99),
                cpu_max=pct(3,100), wall_max=pct(2,100),
                late=sum(r[2] > 40000000 for r in rows), cpu_late=sum(r[3] > 40000000 for r in rows),
                mean_ns=[sum(r[col] for r in rows)//len(rows) for col in (6,8,10)],
                remainder_ns=sum(r[2]-r[6]-r[8]-r[10] for r in rows)//len(rows))


def compare(reference, result, size):
    ids, ends = observed_delivery(reference, size//2)
    if (identity(reference) != identity(result) or identity(result) != (FOLDED, PACK)
            or reference.stdout != result.stdout or observed_delivery(result, size//2) != (ids, ends)):
        raise ValueError("Profile changed replay or model")
    return ids, ends


def projections(reference, result, size):
    ids, _ = compare(reference, result, size)
    rows = [tuple(map(int, line.split()[1:])) for line in result.stderr.splitlines()
            if line.startswith(b"R1_ZERO4 ")]
    total = frames(size//2, 720, 480)
    widths = (128, 128, 128, 128, 140)
    if not total or len(rows) != total*5:
        raise ValueError("Incomplete projection audit")
    skipped = [0]*5
    for i, (width, count) in enumerate(rows):
        if width != widths[i%5] or not 0 <= count <= 62:
            raise ValueError("Invalid projection audit")
        skipped[i%5] += 62-count
    return dict(events=len(ids), event_sha256=sha256(result.stdout).hexdigest(),
                frames=total, checked_rows=total*sum(widths), skipped_groups=skipped,
                # Logical input-vector reads only, excluding weights, tails and audit work.
                input_reads_rows4=sum(count*(width//4) for width, count in rows),
                input_reads_rows8=sum(count*((width+7)//8) for width, count in rows),
                skipped_products=4*sum(n*w for n,w in zip(skipped, widths)))


def analyze(reference, result, size, prior=None):
    ids, ends = compare(reference, result, size)
    dropped = set()
    if prior is not None:
        before, positions = observed_delivery(prior, size//2)
        old = Counter(zip(before, positions))
        new = Counter(zip(ids, ends))
        if identity(prior) != identity(reference) or new-old or any(k != 2 for k, _ in old-new):
            raise ValueError("Unexpected unfiltered control")
        dropped = {end for _, end in old-new}
    rows = [tuple(map(int, line.split()[1:])) for line in result.stderr.splitlines()
            if line.startswith(b"R1_BLOCK ")]
    validate(rows, size, ends)
    check_stages(rows, result.stderr)
    groups = defaultdict(list)
    events = set(ends)
    for row in rows:
        if row[1] != 1280:
            continue
        end = (row[0]+1)*640
        kind = "hit" if end in events else "removed" if end in dropped else "other"
        groups[f"{row[7]}/{kind}"].append(row)
    return dict(events=len(ids), event_sha256=sha256(result.stdout).hexdigest(),
                groups={k: summary(v) for k,v in groups.items()}, partial_bytes=size%1280)


def paired_timing(reference, run, paths, size):
    """ABBA order, ordinary delivery builds. Keep raw times separate from profile runs."""
    samples = []
    for index in (0, 1, 1, 0):
        result = run(paths[index], True)
        ids, ends = compare(reference, result, size)
        stats, = (line for line in result.stderr.splitlines() if line.startswith(b"bytes="))
        fields = dict(item.split("=") for item in stats.decode().split())
        row = {k: int(fields[k]) for k in ("cpu_ns", "full_blocks", "late", "max_feed_ns", "p99_bin_ms")}
        if (row["full_blocks"] != size//1280 or min(row.values()) < 0 or
                row["late"] > row["full_blocks"] or not row["cpu_ns"]):
            raise ValueError("Invalid delivery timing")
        samples.append(dict(index=index, **row))
    return dict(events=len(ids), event_sha256=sha256(reference.stdout).hexdigest(),
                delivery_samples=ends, runs=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "reference"):
        parser.add_argument("--"+key, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--profile", type=Path)
    mode.add_argument("--zero4-check", type=Path)
    mode.add_argument("--timing-pair", type=Path, nargs=2, metavar=("A", "B"),
                      help="Compare ordinary delivery builds in A B B A order")
    for key in ("prior", "qemu", "rootfs"):
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.prior and not args.profile:
        parser.error("Only profiling uses the prior control.")
    if bool(args.qemu) != bool(args.rootfs) or (args.development and args.prior):
        parser.error("Pair QEMU with rootfs. Prior control is only valid for the repeat chain.")
    pcm = (b"".join(p for _, p in development_clips(args.root))
           if args.development else chain(args.root))
    paths = {k:v for k,v in vars(args).items()
             if k in ("reference","profile","zero4_check","prior","qemu") and v}
    if args.timing_pair:
        paths.update(A=args.timing_pair[0], B=args.timing_pair[1])
    def hashes():
        return {k:sha256(path.read_bytes()).hexdigest() for k,path in paths.items()}
    data = dict(bytes=len(pcm), pcm=sha256(pcm).hexdigest(), binaries=hashes(), dry_run=args.dry_run)
    if args.timing_pair and data["binaries"]["A"] == data["binaries"]["B"]:
        parser.error("Use distinct timing builds")
    if not args.dry_run:
        def run(exe, candidate=False):
            cmd = [exe.resolve(), "--blocks" if candidate and args.profile else "--delivery"]
            if candidate and args.qemu:
                cmd = [args.qemu.resolve(), "-cpu", "max", "-L", args.rootfs.resolve()] + cmd
            return subprocess.run(cmd, input=pcm, capture_output=True, check=True, timeout=600)
        reference = run(args.reference)
        if args.timing_pair:
            data.update(paired_timing(reference, run, args.timing_pair, len(pcm)))
        elif args.zero4_check:
            data.update(projections(reference, run(args.zero4_check, True), len(pcm)))
        else:
            data.update(analyze(reference, run(args.profile, True), len(pcm),
                                run(args.prior) if args.prior else None))
        if data["binaries"] != hashes():
            raise ValueError("Changed programs")
    print(json.dumps(data, sort_keys=True))


if __name__ == "__main__":
    main()
