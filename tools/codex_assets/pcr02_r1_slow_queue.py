"""Isolated 40 ms queue regression. Never publish retry candidates as wake events."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tempfile

if __package__:
    from . import pcr02_r1_paced as timing, pcr02_r1_soak as soak
else:
    import pcr02_r1_paced as timing, pcr02_r1_soak as soak


PCM = "ab53dd2723548c7f592e085eb7e713e56cc8c54def8e33b5001ef088845f8d0e"
DENSE_PCM = "e4be3e229f6090c812709c0dbccd64661d7d5848d90bac923b2f83c96287d157"
CASES = ((16, 100, 0), (16, 100, 10), (16, 90, 18), (16, 100, 18),
         (20, 100, 18), (20, 100, 21))


def verify(case, record, code, reference):
    if case not in CASES:
        raise ValueError("Unknown queue case")
    cap, seq, wait = case
    lost = cap if wait > cap else 0
    base = seq+1+lost if lost else 0
    expected_code = 3 if lost else 0
    lines = record.splitlines(keepends=True)
    if (code != expected_code or len(lines) != (8 if lost else 9)
            or lines[-1] != f"result={code}\n".encode()
            or lines[-2] != f"stall cap={cap} seq={seq} count={wait} ring_bytes={cap*1304}\n".encode()
            or b"".join(lines[:2]) != reference):
        raise ValueError("Invalid queue result or primary events")
    stats = timing.counters(lines[2])
    metrics = timing.metrics(subprocess.CompletedProcess([], code, reference, lines[3]),
                             stats, soak.sdk_models()[1])
    if (stats["frames"] != 330 or stats["consumed"] != 330-lost or stats["events"] != 2
            or stats["dropped"] != lost or stats["resets"] != int(bool(lost))
            or not max(1, min(cap, wait)) <= stats["high"] <= cap
            or stats["max_wait_ns"] + stats["max_jitter_ns"] < wait*40000000
            or stats["elapsed_ns"] < 13200000000 or stats["completion_late"] > 330-lost
            or not 0 < metrics["feed_cpu_ns"] <= stats["cpu_ns"]):
        raise ValueError("Invalid queue accounting")
    stale = int(bool(lost) and seq == 100)
    cancelled = int(bool(lost) and seq == 90)
    stops = {0: 201360, 107: 133200, 117: 126480, 121: 124080}
    expected = [] if lost else [(100, 0, 64560)]
    stop = stops[base]
    expected.append((base+(stop-1)//640, base, stop))
    if lines[-3] != f"retry proposed={len(expected)} stale={stale} cancelled={cancelled}\n".encode():
        raise ValueError("Wrong retry generation")
    delays = []
    for row, target in zip(lines[4:-3], expected):
        match = re.fullmatch(rb"candidate seq=([0-9]+) base=([0-9]+) stop=([0-9]+) delay_ns=([0-9]+)\n", row)
        if not match:
            raise ValueError("Invalid candidate")
        index, origin, dependency, delay = map(int, match.groups())
        if ((index, origin, dependency) != target or not 0 <= delay <= stats["max_finish_ns"]
                or (index == seq and delay < wait*40000000)):
            raise ValueError("Stale or mistimed candidate")
        delays.append(delay)
    return dict(case=case, exit=code, dropped=lost, stale=stale, cancelled=cancelled,
                candidate_blocks=[v[0] for v in expected], delay_ns=delays,
                depth=stats["high"], late=stats["completion_late"])


def dense_audio(audio):
    dense = audio[:15360*2] + audio[15360*2:65760*2]*36
    if sha256(dense).hexdigest() != DENSE_PCM:
        raise ValueError("Unexpected dense input")
    return dense


def verify_dense(cap, record, code):
    """36 independent delivery positions from one repeated development clip."""
    lines = record.splitlines(keepends=True)
    if (cap not in (16, 20) or code or len(lines) != 41 or lines[-3:] != [
            b"retry proposed=36 stale=0 cancelled=0\n",
            f"stall cap={cap} seq=100 count=0 ring_bytes={cap*1304}\n".encode(),
            b"result=0\n"]):
        raise ValueError("Invalid dense queue result")
    # The first 32 rows drain during feed, the tail follows the timing rows.
    stats = timing.counters(lines[32])
    metrics = timing.metrics(subprocess.CompletedProcess([], code, b"", lines[33]),
                             stats, soak.sdk_models()[1])
    if (stats["frames"] != 2859 or stats["consumed"] != 2859 or stats["events"]
            or stats["resets"] or stats["dropped"] or not 1 <= stats["high"] <= cap
            or stats["elapsed_ns"] < 2859*40000000
            or not stats["producer_late"] <= stats["completion_late"] <= 2859
            or max(stats["max_wait_ns"], stats["max_jitter_ns"], stats["max_feed_ns"])
            > stats["max_finish_ns"]):
        raise ValueError("Invalid dense timing")
    delays = []
    for index, line in enumerate(lines[:32] + lines[34:-3]):
        stop = 64560 + index*50400
        prefix = f"candidate seq={(stop-1)//640} base=0 stop={stop} delay_ns=".encode()
        if not line.startswith(prefix) or not re.fullmatch(rb"[0-9]+\n", line[len(prefix):]):
            raise ValueError("Wrong dense candidate")
        delays.append(int(line[len(prefix):]))
    if max(delays) > stats["max_finish_ns"]:
        raise ValueError("Wrong dense delay")
    return dict(cap=cap, proposals=len(delays), max_delay_ns=max(delays),
                stats=stats, metrics=metrics)


def verify_schedule(record, schedule, consumed, dense):
    lines = record.splitlines(keepends=True)
    if schedule not in ("chunks", "frames") or len(lines) < 4:
        raise ValueError("Missing queue schedule")
    match = re.fullmatch(rb"schedule (chunks|frames)((?: [0-9]+){7})\n", lines[-3])
    if not match or match[1].decode() != schedule:
        raise ValueError("Unexpected queue schedule or histogram")
    histogram = list(map(int, match[2].split()))
    work = sum(i*n for i, n in enumerate(histogram))
    # 3811 primary frames and exactly 55 accelerated frames per proposal.
    if (sum(histogram) != consumed or (dense and work != 3811+36*55)
            or (schedule == "frames" and histogram[6])):
        raise ValueError("Invalid classifier frame counts")
    return dict(schedule=schedule, frames_per_block=histogram, classifier_frames=work)


def check_record(case, record, code, reference, schedule=None, dense=False):
    extra = {}
    if schedule:
        extra = verify_schedule(record, schedule, 2859 if dense else
                                330 - (case[0] if case[2] > case[0] else 0), dense)
        lines = record.splitlines(keepends=True)
        del lines[-3]
        record = b"".join(lines)
    result = verify_dense(case[0], record, code) if dense else verify(case, record, code, reference)
    result.update(extra)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pcm", "sdk", "bin"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--qemu", type=Path)
    parser.add_argument("--rootfs", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--schedule", choices=("chunks", "frames"),
                        help="Select retry budget and audit classifier calls per block")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--case", nargs=3, type=int, metavar=("CAP", "BLOCK", "WAIT"))
    mode.add_argument("--dense", choices=(16, 20), type=int, metavar="CAP",
                      help="Repeat slow K2 36 times with a 16 or 20 slot queue")
    args = parser.parse_args()
    if bool(args.qemu) != bool(args.rootfs):
        parser.error("Pair --qemu and --rootfs")
    cases = [tuple(args.case)] if args.case else CASES
    if args.dense:
        cases = [(args.dense, 100, 0)]
    elif any(case not in CASES for case in cases):
        parser.error("Unknown queue case")
    cmd = [args.qemu.resolve(strict=True), "-cpu", "max", "-L", args.rootfs.resolve(strict=True)] if args.qemu else []
    audio = args.pcm.read_bytes()
    if sha256(audio).hexdigest() != PCM:
        raise ValueError("Unexpected adjacent audio")
    paths = {str(cap): (args.bin / f"r1_slow_queue{cap}").resolve(strict=True) for cap, _, _ in cases}
    paths["host"] = args.sdk.resolve(strict=True)
    if cmd:
        paths["qemu"] = cmd[0]

    def hashes():
        return {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}

    report = dict(pcm=PCM, binaries=hashes(), results=[])
    flags = []
    if args.schedule:
        report["schedule"] = args.schedule
        flags = ["--schedule", args.schedule]
    if args.dense:
        dense = dense_audio(audio)
        report["dense_pcm"] = DENSE_PCM
    if not args.dry_run:
        with tempfile.TemporaryDirectory() as folder:
            for case in cases:
                cap, seq, wait = case
                source = args.pcm.resolve()
                if args.dense:
                    source = Path(folder)/"dense.pcm"
                    source.write_bytes(dense)
                start = seq+1+cap if wait > cap else 0
                data = dense if args.dense else audio[start*1280:]
                ref = subprocess.run([paths["host"], "--live-timing"], input=data,
                                     capture_output=True, check=True, timeout=60)
                callbacks = soak.sdk_score(ref, len(data)//2, [], soak.sdk_models()[1])["callbacks"]
                if [w for w, _ in callbacks] != ([] if args.dense else [2, 1]):
                    raise ValueError("Unexpected primary controls")
                out = Path(folder)/"-".join(map(str, case))
                run = subprocess.run([*cmd, paths[str(cap)], *flags, "--stall", str(seq), str(wait),
                                      "--record", source, out], capture_output=True, timeout=180 if args.dense else 90)
                report["results"].append(check_record(case, out.read_bytes(), run.returncode,
                                                      ref.stdout, args.schedule, bool(args.dense)))
        if report["binaries"] != hashes() or args.pcm.read_bytes() != audio:
            raise ValueError("Inputs changed")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
