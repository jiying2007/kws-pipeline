"""Compare fixed-clock, queued playback with unpaced playback of Qwen20."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_r1_stream import datasets
    from .pcr02_arm_replay import identity
else:
    from pcr02_r1_stream import datasets
    from pcr02_arm_replay import identity


def counters(stderr):
    row, = [s for s in stderr.splitlines() if s.startswith(b"paced ")]
    fields = {}
    for part in row.decode("ascii").split()[1:]:
        key, value = part.split("=")
        if key in fields or not value.isdecimal():
            raise ValueError("Duplicate or invalid counter")
        fields[key] = int(value)
    required = {"frames", "consumed", "dropped", "resets", "high", "events",
                "producer_late", "slow", "completion_late", "max_jitter_ns", "max_wait_ns",
                "max_feed_ns", "max_thread_ns", "max_finish_ns", "max_event_ns",
                "elapsed_ns", "cpu_ns", "peak_rss_kib"}
    if fields.keys() != required:
        raise ValueError("Unexpected paced counters")
    return fields


def verify(result, reference, frames):
    if result.returncode or result.stdout != reference or not reference:
        raise ValueError("Nonzero exit or event mismatch")
    fields = counters(result.stderr)
    if (fields["frames"] != frames or fields["consumed"] != frames
            or fields["dropped"] or fields["resets"] or not 1 <= fields["high"] <= 16
            or fields["events"] != len(reference.splitlines())
            or fields["elapsed_ns"] < frames * 40000000
            or max(fields["producer_late"], fields["slow"]) > fields["completion_late"]
            or fields["completion_late"] > frames
            or fields["max_finish_ns"] < max(fields[k] for k in
                                              ("max_jitter_ns", "max_wait_ns", "max_feed_ns"))):
        raise ValueError("Inconsistent timing, queue or continuity counters")
    return fields


def metrics(result, stats, expected):
    line, = [s for s in result.stderr.splitlines() if s.startswith(b"paced_metrics ")]
    fields = {}
    for part in line.decode("ascii").split()[1:]:
        key, value = part.split("=")
        if key in fields:
            raise ValueError("Duplicate metric")
        fields[key] = value
    if (fields.pop("model", None), fields.pop("pack", None)) != expected:
        raise ValueError("Paced model or pack differs from reference")
    kinds = ("cpu_over", "feed_over", "queue_over", "jitter_over")
    if set(fields) != set(kinds) | {"feed_cpu_ns"} or not all(v.isdecimal() for v in fields.values()):
        raise ValueError("Invalid worker counters")
    counts = {k: int(v) for k, v in fields.items()}
    if (sum(counts[k] for k in kinds) != stats["completion_late"] or
            counts["feed_over"] + counts["cpu_over"] != stats["slow"] or
            not stats["max_thread_ns"] <= counts["feed_cpu_ns"] <= stats["consumed"]*stats["max_thread_ns"]):
        raise ValueError("Inconsistent worker timing")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paced", "replay"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--metrics", action="store_true", help="Check model and worker budget counters")
    parser.add_argument("--qemu", type=Path, help="Run only the paced program under ARM QEMU max")
    parser.add_argument("--rootfs", type=Path)
    args = parser.parse_args()
    if bool(args.qemu) != bool(args.rootfs):
        parser.error("Pair --qemu with --rootfs")
    clips = next(datasets(args.root))[1][:20]
    pcm = b"".join(p for _, p in clips) * args.rounds
    if len(pcm) != 874 * 1280 * args.rounds:
        parser.error("Expected 874 complete 40 ms frames per round")
    def hashes():
        return {role: hashlib.sha256(getattr(args, role).read_bytes()).hexdigest()
                for role in ("paced", "replay", "qemu") if getattr(args, role)}
    identities = hashes()
    if identities["paced"] == identities["replay"]:
        parser.error("Expected distinct executables")
    print(json.dumps(dict(executables=identities, frames=len(pcm) // 1280)), flush=True)
    if args.dry_run:
        return
    ref = subprocess.run([args.replay.resolve()], input=pcm, check=True,
                         capture_output=True, timeout=60 * args.rounds)
    stats = [line for line in ref.stderr.splitlines() if line.startswith(b"bytes=")]
    if len(stats) != 1 or not stats[0].startswith(
            f"bytes={len(pcm)} events={len(ref.stdout.splitlines())} ".encode()):
        raise ValueError("Unpaced input was incomplete")
    cmd = [args.paced.resolve()] + (["--metrics"] if args.metrics else [])
    if args.qemu:
        cmd = [args.qemu.resolve(), "-cpu", "max", "-L", args.rootfs.resolve(strict=True)] + cmd
    result = subprocess.run(cmd, input=pcm, capture_output=True,
                            timeout=60 * args.rounds)
    if hashes() != identities:
        raise ValueError("Executable changed")
    counters = verify(result, ref.stdout, len(pcm) // 1280)
    report = dict(verified=counters, event_sha256=hashlib.sha256(result.stdout).hexdigest(),
                  pcm_sha256=hashlib.sha256(pcm).hexdigest())
    if args.metrics:
        report["worker"] = metrics(result, counters, identity(ref))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
