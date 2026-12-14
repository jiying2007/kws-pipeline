"""PCR02 read-only ADB sync sampling for a known business PID. Never opens a device shell."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time


def pid_value(value):
    if not value.isascii() or not value.isdecimal() or not 1 < int(value) <= 4194304:
        raise ValueError("Invalid business or parent PID")
    return int(value)


def read_files(serial, pid, system=False):
    files = [f"/proc/{pid}/stat"]
    if system:
        files.extend(("/proc/uptime", "/proc/meminfo", "/proc/loadavg"))
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(["adb", "-s", serial, "pull", *files, directory], check=True,
                       timeout=15, capture_output=True)
        return {Path(name).name: (Path(directory)/Path(name).name).read_text(encoding="ascii")
                for name in files}


def process(line, pid, name):
    fields = line.split()
    if (len(fields) < 24 or fields[:2] != [str(pid), f"({name})"] or
            fields[2] not in ("R", "S", "D", "T", "t", "I")):
        raise ValueError("Missing, exited or unexpected process")
    parent, user, kernel, threads, start, rss = (int(fields[i]) for i in (3, 13, 14, 19, 21, 23))
    if min(parent, threads, start) <= 0 or min(user, kernel, rss) < 0:
        raise ValueError("Invalid process counters")
    return (pid, start, parent), dict(cpu_ticks=user+kernel, threads=threads, rss_pages=rss,
                                      state=fields[2])


def sample(serial, pid):
    chain = []
    for name in ("prog_pcr02", "prog_daemon", "prog_daemon"):
        files = read_files(serial, pid, not chain)
        identity, values = process(files["stat"], pid, name)
        if not chain:
            row = values
            row["uptime"] = float(files["uptime"].split()[0])
            available, = (line.split() for line in files["meminfo"].splitlines()
                          if line.startswith("MemAvailable:"))
            if available[2:] != ["kB"]:
                raise ValueError("Unexpected memory unit")
            row["available_kib"] = int(available[1])
            row["load1"] = float(files["loadavg"].split()[0])
            if not all(math.isfinite(row[k]) and row[k] >= 0 for k in ("uptime", "load1", "available_kib")):
                raise ValueError("Invalid system sample")
        chain.append(identity)
        if len(chain) < 3:
            pid = pid_value(str(identity[2]))
    if len({item[0] for item in chain}) != 3 or chain[-1][2] != 1:
        raise ValueError("Unexpected parent chain")
    business = chain[0][0]
    after, _ = process(read_files(serial, business)["stat"], business, "prog_pcr02")
    if after != chain[0]:
        raise ValueError("Business process changed while reading parents")
    return chain, row


def summarize(samples):
    if len(samples) < 2:
        raise ValueError("Insufficient samples")
    first, last = samples[0], samples[-1]
    for previous, current in zip(samples, samples[1:]):
        if current["uptime"] <= previous["uptime"] or current["cpu_ticks"] < previous["cpu_ticks"]:
            raise ValueError("Clock or process counter discontinuity")
    result = dict(samples=len(samples), elapsed_device_s=round(last["uptime"]-first["uptime"], 2),
                  cpu_ticks=last["cpu_ticks"]-first["cpu_ticks"])
    for key in ("threads", "rss_pages", "available_kib", "load1"):
        values = [row[key] for row in samples]
        result[key] = [min(values), max(values)]
    result["states"] = sorted({row["state"] for row in samples})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True, help="Explicit already-connected ADB transport")
    parser.add_argument("--pid", required=True, type=pid_value)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--interval", type=int, default=15)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.samples <= 60 or not 5 <= args.interval <= 300:
        parser.error("Use 2..60 samples and a 5..300 second interval")
    if args.dry_run:
        print(json.dumps(dict(device_access=False, samples=args.samples, interval_s=args.interval)))
        return
    baseline, rows = None, []
    try:
        for i in range(args.samples):
            if i:
                time.sleep(args.interval)
            chain, row = sample(args.serial, args.pid)
            if baseline is None:
                baseline = chain
            if baseline != chain:
                raise ValueError("Process chain changed")
            rows.append(row)
        report = summarize(rows)
    except (ValueError, OSError, IndexError, subprocess.SubprocessError) as error:
        print(json.dumps(dict(complete=False, samples=len(rows), error=type(error).__name__)))
        return 1
    print(json.dumps(dict(complete=True, **report), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
