#!/usr/bin/env python3
from __future__ import annotations

import argparse
import array
import json
import math
import os
import pathlib
import socket
import struct
import subprocess
import time

from runtime_soak_contract import (
    CPU_MEASUREMENT_CONTRACT_ID, CPU_PERCENT_SEMANTICS,
    RUNTIME_SOAK_SCHEMA_VERSION, cpu_percent,
)


def read_text(path: pathlib.Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def process_rss_kib(pid: int) -> float | None:
    text = read_text(pathlib.Path(f"/proc/{pid}/status"))
    if text is None:
        return None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            try:
                return float(line.split()[1])
            except (IndexError, ValueError):
                return None
    return None


def process_cpu_seconds(pid: int) -> float | None:
    text = read_text(pathlib.Path(f"/proc/{pid}/stat"))
    if text is None:
        return None
    end = text.rfind(")")
    if end < 0 or end + 2 >= len(text):
        return None
    fields = text[end + 2 :].split()
    # After pid/comm, fields[0] is proc-stat field 3 (state).
    # utime/stime are fields 14/15, therefore indexes 11/12 here.
    if len(fields) <= 12:
        return None
    try:
        ticks = int(fields[11]) + int(fields[12])
        hz = int(os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError):
        return None
    return ticks / float(hz) if hz > 0 else None


def process_thread_count(pid: int) -> int | None:
    text = read_text(pathlib.Path(f"/proc/{pid}/status"))
    for line in (text or "").splitlines():
        if line.startswith("Threads:"):
            try:
                count = int(line.split()[1])
                return count if count > 0 else None
            except (IndexError, ValueError):
                return None
    return None


def online_cpu_count() -> int:
    value = os.cpu_count()
    return value if isinstance(value, int) and value > 0 else 1


def thermal_max_c() -> float | None:
    values: list[float] = []
    for path in pathlib.Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        text = read_text(path)
        try:
            value = float(text) if text is not None else None
        except ValueError:
            value = None
        if value is not None:
            values.append(value / 1000.0 if value > 1000.0 else value)
    return max(values) if values else None


def receive_drain_ack(control: socket.socket, pid: int) -> int:
    # Linux attaches the PID of the sender, not the process that created the
    # socketpair. SO_PEERCRED would instead name the collector at creation.
    ucred = struct.Struct("=iII")
    message, control_messages, flags, _ = control.recvmsg(
        2, socket.CMSG_SPACE(ucred.size), socket.MSG_CMSG_CLOEXEC
    )
    credentials = []
    unexpected = False
    for level, kind, data in control_messages:
        if level == socket.SOL_SOCKET and kind == socket.SCM_CREDENTIALS and len(data) == ucred.size:
            credentials.append(ucred.unpack(data)[0])
        else:
            unexpected = True
            if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                fds = array.array("i")
                fds.frombytes(data[:len(data) - len(data) % fds.itemsize])
                for fd in fds:
                    os.close(fd)
    if message != b"A":
        raise RuntimeError("expected drain acknowledgement from a live soak child")
    if unexpected or flags & socket.MSG_CTRUNC or credentials != [pid]:
        raise RuntimeError("soak drain acknowledgement did not come from the measured process")
    return credentials[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", required=True, type=float)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--sample-seconds", type=float, default=60.0)
    parser.add_argument("--session-id", help="join this soak and the child's realtime block journal")
    parser.add_argument("--clock-id", help="capture clock namespace for a scored realtime journal (CLOCK_MONOTONIC)")
    parser.add_argument("--drain-timeout-seconds", type=float,
                        help="opt in to drain/ack/release on KWS_SOAK_DRAIN_FD (requires --clock-id)")
    parser.add_argument(
        "--command",
        required=True,
        nargs=argparse.REMAINDER,
        help="child command and all remaining arguments; place this option last",
    )
    args = parser.parse_args()
    if not all(math.isfinite(value) and value > 0.0 for value in (args.hours, args.sample_seconds)):
        raise ValueError("hours and sample-seconds must be > 0")
    if not args.command:
        parser.error("--command requires a child executable")
    if args.session_id is not None and not args.session_id.strip():
        parser.error("--session-id must contain a non-whitespace character")

    if args.clock_id is not None and (not args.clock_id.strip() or args.session_id is None):
        parser.error("--clock-id requires a nonempty clock ID and --session-id")
    drain_timeout = args.drain_timeout_seconds
    if drain_timeout is not None:
        if args.clock_id is None or not math.isfinite(drain_timeout) or not 0 < drain_timeout <= 60:
            parser.error("--drain-timeout-seconds must be in (0, 60] and requires --clock-id")
        if not all(hasattr(socket, name) for name in ("SO_PASSCRED", "SCM_CREDENTIALS", "MSG_CMSG_CLOEXEC")):
            parser.error("drain mode requires Linux sender credentials")
        if args.output.exists():
            parser.error("drain mode requires a fresh --output")
    capacity_cpus = online_cpu_count()
    child_env = None
    if args.session_id is not None:
        child_env = dict(os.environ, KWS_SOAK_SESSION_ID=args.session_id)
    if args.clock_id is not None:
        child_env["KWS_SOAK_CLOCK_ID"] = args.clock_id
    control = None
    if drain_timeout is None:
        started_ns = time.monotonic_ns()
        process = subprocess.Popen(args.command, env=child_env)
    else:
        control, child = socket.socketpair()
        try:
            with child:
                control.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
                child_env["KWS_SOAK_DRAIN_FD"] = str(child.fileno())
                started_ns = time.monotonic_ns()
                process = subprocess.Popen(args.command, env=child_env, pass_fds=(child.fileno(),))
        except BaseException:
            control.close()
            raise

    def sample(at_ns: int) -> dict:
        return {
            "elapsed_s": (at_ns - started_ns) / 1e9,
            "rss_kib": process_rss_kib(process.pid),
            "cpu_seconds": process_cpu_seconds(process.pid),
            "thread_count": process_thread_count(process.pid),
            "temp_c": thermal_max_c(),
        }

    samples: list[dict] = []
    completed_requested_duration = False
    drain = None
    try:
        initial_cpu = process_cpu_seconds(process.pid)
        duration_s = args.hours * 3600.0
        while True:
            now_ns = time.monotonic_ns()
            elapsed_s = (now_ns - started_ns) / 1e9
            if process.poll() is not None:
                raise RuntimeError(f"soak command exited early: {process.returncode}")
            if elapsed_s >= duration_s:
                completed_requested_duration = True
                break
            samples.append(sample(now_ns))
            time.sleep(min(args.sample_seconds, max(0.0, duration_s - (time.monotonic_ns() - started_ns) / 1e9)))

        if control is not None:
            request_ns = time.monotonic_ns()
            deadline_ns = request_ns + round(drain_timeout * 1e9)
            control.settimeout(drain_timeout)
            control.sendall(b"D")
            while True:
                remaining = (deadline_ns - time.monotonic_ns()) / 1e9
                if remaining <= 0:
                    raise RuntimeError("soak drain acknowledgement timed out")
                control.settimeout(min(args.sample_seconds, remaining))
                try:
                    ack_pid = receive_drain_ack(control, process.pid)
                except TimeoutError:
                    now_ns = time.monotonic_ns()
                    if now_ns < deadline_ns:
                        samples.append(sample(now_ns))
                    continue
                ack_ns = time.monotonic_ns()
                if ack_ns > deadline_ns:
                    raise RuntimeError("soak drain acknowledgement timed out")
                if process.poll() is not None:
                    raise RuntimeError("expected drain acknowledgement from a live soak child")
                break

        final_ns = time.monotonic_ns()
        samples.append(sample(final_ns))
        if control is not None:
            if process.poll() is not None or any(samples[-1][key] is None for key in
                                                  ("rss_kib", "cpu_seconds", "thread_count")):
                raise RuntimeError("soak child did not remain measurable through the final sample")
            release_ns = time.monotonic_ns()
            control.settimeout(drain_timeout)
            control.sendall(b"R")
            if control.recv(1) != b"":
                raise RuntimeError("unexpected soak data after drain acknowledgement")
            remaining = drain_timeout - (time.monotonic_ns() - release_ns) / 1e9
            if remaining <= 0:
                raise RuntimeError("soak child exit timed out after release")
            if process.wait(timeout=remaining) != 0:
                raise RuntimeError(f"soak child failed after release: {process.returncode}")
            drain = {"protocol": "linux-fd-dar-v2", "request_ns": request_ns,
                     "ack_ns": ack_ns, "ack_pid": ack_pid, "release_ns": release_ns}
    finally:
        if control is not None:
            control.close()
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    # Exclude process termination/wait time from the measured CPU interval.
    elapsed_s = samples[-1]["elapsed_s"]
    last_cpu = samples[-1]["cpu_seconds"]
    process_cpu_time = None
    average_cpu_percent = None
    if initial_cpu is not None and last_cpu is not None and elapsed_s > 0.0:
        process_cpu_time = last_cpu - initial_cpu
        average_cpu_percent = cpu_percent(process_cpu_time, elapsed_s)
    thread_values = [row["thread_count"] for row in samples if row["thread_count"] is not None]

    rss_values = [
        row["rss_kib"] for row in samples if row["rss_kib"] is not None
    ]
    temp_values = [
        row["temp_c"] for row in samples if row["temp_c"] is not None
    ]
    result = {
        "schema_version": RUNTIME_SOAK_SCHEMA_VERSION,
        "command": args.command,
        "pid": process.pid,
        "cpu_capacity_count": capacity_cpus,
        "measurement_contract_id": CPU_MEASUREMENT_CONTRACT_ID,
        "cpu_percent_semantics": CPU_PERCENT_SEMANTICS,
        "process_cpu_seconds": process_cpu_time,
        "wall_seconds": elapsed_s,
        "max_thread_count": max(thread_values) if thread_values else None,
        "audio_seconds": None,
        "cpu_seconds_per_audio_second": None,
        "requested_hours": args.hours,
        "elapsed_seconds": elapsed_s,
        "elapsed_hours": elapsed_s / 3600.0,
        "completed_requested_duration": completed_requested_duration,
        "termination_returncode": process.returncode,
        "sample_seconds": args.sample_seconds,
        "initial_cpu_seconds": initial_cpu,
        "samples": samples,
        "max_rss_kib": max(rss_values) if rss_values else None,
        "average_cpu_percent": average_cpu_percent,
        "max_temp_c": max(temp_values) if temp_values else None,
    }
    if args.session_id is not None:
        result["session_id"] = args.session_id
    if args.clock_id is not None:
        result["monotonic_window"] = {"clock_id": args.clock_id, "start_ns": started_ns, "stop_ns": final_ns}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if drain is not None:
        result["drain"] = drain
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with args.output.open("x" if drain is not None else "w", encoding="utf-8") as out:
        out.write(payload)
    print(f"wrote soak evidence: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
