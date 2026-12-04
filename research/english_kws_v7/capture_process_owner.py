"""Observe one acquisition child and preserve its original terminal return.

Linux process ownership only. The command must be independently authorized;
there is no model, microphone, retry, outcome repair or physical-origin claim.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import select
import subprocess
import time

SCHEMA = "ssc305-v7-capture-process-owner-v1"
CAPTURE_FILES = {"journal": "journal.jsonl", "pcm": "input.s16le", "outcome": "outcome.json"}
OWNERSHIP = "linux-subreaper-pid-startticks-pidfd-v1"


def file_pin(path):
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
            total += len(block)
    return dict(bytes=total, sha256=h.hexdigest())


def write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


class OwnerInterrupted(Exception):
    pass


def interrupted(number, _frame):
    raise OwnerInterrupted(number)


def process_stat(pid):
    try:
        raw = Path("/proc", str(pid), "stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    fields = raw.rsplit(") ", 1)[1].split()
    return dict(pid=pid, state=fields[0], ppid=int(fields[1]), start_ticks=int(fields[19]))


def process_table():
    # Read process ancestry metadata only, never command lines or environments.
    result = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdecimal():
            row = process_stat(int(entry.name))
            if row is not None:
                result[row["pid"]] = row
    return result


class OwnedProcesses:
    """One isolated owner, child subreaping and identity-safe pidfd signals."""
    def __init__(self):
        self.pid = os.getpid()
        self.start_ticks = process_stat(self.pid)["start_ticks"]
        self.records = {}
        self.primary = None
        self.active = False
        self.metadata_errors = []
        self.old_subreaper = ctypes.c_int()
        self.libc = ctypes.CDLL(None, use_errno=True)

    def begin(self):
        if (os.uname().sysname != "Linux" or not hasattr(os, "pidfd_open")
                or not hasattr(signal, "pidfd_send_signal")):
            raise ValueError("Linux procfs, subreaper and pidfd support required")
        if len(list(Path("/proc/self/task").iterdir())) != 1 or signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
            raise ValueError("dedicated single-thread owner with default SIGCHLD required")
        if any(row["ppid"] == self.pid for row in process_table().values()):
            raise ValueError("dedicated owner must not have unrelated existing children")
        fd = os.pidfd_open(self.pid, 0)
        try:
            signal.pidfd_send_signal(fd, 0, None, 0)
        finally:
            os.close(fd)
        if self.libc.prctl(37, ctypes.byref(self.old_subreaper), 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "read child-subreaper state")
        if self.libc.prctl(36, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "enable child subreaper")
        self.active = True

    @staticmethod
    def alive(record):
        poller = select.poll()
        poller.register(record["pidfd"], select.POLLIN)
        return not poller.poll(0)

    def register(self, row, relation, parent=None):
        key = (row["pid"], row["start_ticks"])
        if key in self.records:
            return self.records[key]
        if parent is not None and not self.alive(parent):
            return None
        try:
            fd = os.pidfd_open(row["pid"], 0)
        except ProcessLookupError:
            return None
        current = process_stat(row["pid"])
        expected_parent = self.pid if parent is None else parent["pid"]
        if (current is None or current["start_ticks"] != row["start_ticks"]
                or current["ppid"] != expected_parent
                or (parent is not None and not self.alive(parent))):
            os.close(fd)
            return None
        # Signals use this handle, never a reusable PID or process-group ID.
        self.records[key] = dict(pid=row["pid"], start_ticks=row["start_ticks"],
                                 relation=relation, pidfd=fd, signals=[], parent_pid=expected_parent,
                                 parent_start_ticks=self.start_ticks if parent is None else parent["start_ticks"])
        return self.records[key]

    def root(self, pid):
        self.primary = pid
        row = process_stat(pid)
        if row is None:
            raise ValueError("original child process identity unavailable")
        if self.register(row, "primary_child") is None:
            raise ValueError("original child parent identity unavailable")

    def collect(self):
        if not self.active:
            return
        table = process_table()
        owned = {r["pid"]: r for r in self.records.values()
                 if r["pid"] in table and table[r["pid"]]["start_ticks"] == r["start_ticks"] and self.alive(r)}
        changed = True
        while changed:
            changed = False
            for row in table.values():
                if row["pid"] == self.pid or (row["pid"], row["start_ticks"]) in self.records:
                    continue
                if row["ppid"] in owned or row["ppid"] == self.pid:
                    relation = "owned_descendant" if row["ppid"] in owned else "adopted_by_isolated_subreaper"
                    record = self.register(row, relation, owned.get(row["ppid"]))
                    if record is not None:
                        if self.alive(record):
                            owned[row["pid"]] = record
                        changed = True

    def live(self):
        return [record for record in self.records.values() if self.alive(record)]

    def reap(self):
        for record in self.records.values():
            if record["pid"] == self.primary:
                continue  # Popen preserves the primary child's actual return.
            row = process_stat(record["pid"])
            if row is not None and row["start_ticks"] == record["start_ticks"] and row["ppid"] == self.pid:
                try:
                    os.waitpid(record["pid"], os.WNOHANG)
                except ChildProcessError:
                    pass

    def stop(self):
        previous = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            for number, seconds in ((signal.SIGTERM, 1), (signal.SIGKILL, 2)):
                deadline = time.monotonic() + seconds
                while True:
                    self.refresh()
                    live = self.live()
                    if not live:
                        break
                    for record in live:
                        if number not in record["signals"]:
                            try:
                                signal.pidfd_send_signal(record["pidfd"], number, None, 0)
                            except ProcessLookupError:
                                pass
                            except OSError as error:
                                self.metadata_errors.append(type(error).__name__)
                            record["signals"].append(number)
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(.01)
            self.refresh()
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)

    def refresh(self):
        try:
            self.collect()
            self.reap()
        except (OSError, ValueError, IndexError) as error:
            self.metadata_errors.append(type(error).__name__)

    def receipt(self):
        remaining = [dict(pid=r["pid"], start_ticks=r["start_ticks"]) for r in self.live()]
        return dict(method=OWNERSHIP, dedicated_owner=True, subreaper_enabled=self.active,
                    owner_pid=self.pid, owner_start_ticks=self.start_ticks,
                    tracked=[{k: r[k] for k in ("pid", "start_ticks", "relation", "parent_pid", "parent_start_ticks", "signals")}
                             for r in self.records.values()],
                    remaining_live=remaining, metadata_errors=self.metadata_errors,
                    all_owned_terminated=not remaining and not self.metadata_errors)

    def close(self):
        try:
            if self.active and self.libc.prctl(36, self.old_subreaper.value, 0, 0, 0) != 0:
                raise OSError(ctypes.get_errno(), "restore child-subreaper state")
        finally:
            for record in self.records.values():
                os.close(record["pidfd"])


def observe(command, capture_directory, output, timeout_seconds):
    """Launch once; persist raw stdout/stderr before interpreting any return."""
    if os.name != "posix" or not command or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("explicit Linux command and positive finite timeout required")
    output.mkdir(mode=0o700, exist_ok=False)
    code_pin = file_pin(Path(__file__))
    write_new(output / "STARTED.json", dict(schema=SCHEMA, command=list(command),
              timeout_seconds=timeout_seconds, collector_sha256=code_pin["sha256"], automatic_retry=False,
              ownership_method=OWNERSHIP, cleanup_term_grace_seconds=1, cleanup_kill_wait_seconds=2))
    process = None
    termination = "owner_error"
    errors = []
    streams = []
    owned = OwnedProcesses()
    tree_receipt = None
    previous = {s: signal.signal(s, interrupted) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        owned.begin()
        for name in ("stdout.bin", "stderr.bin"):
            streams.append((output / name).open("xb", buffering=0))
        process = subprocess.Popen(list(command), stdin=subprocess.DEVNULL,
                    stdout=streams[0], stderr=streams[1], start_new_session=True)
        owned.root(process.pid)
        try:
            deadline = time.monotonic() + timeout_seconds
            while True:
                owned.collect()
                if process.poll() is not None:
                    break
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(command, timeout_seconds)
                time.sleep(min(.02, max(0, deadline - time.monotonic())))
            termination = "exited"
        except subprocess.TimeoutExpired:
            termination = "timeout"
        except OwnerInterrupted:
            termination = "interrupted"
    except BaseException as error:
        errors.append(type(error).__name__)
    finally:
        # Cancellation cannot interrupt cleanup and strand an adopted process.
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, signal.SIG_IGN)
        try:
            # A successful primary exit does not close the acquisition while
            # descendants still execute or retain the original output handles.
            owned.stop()
            if termination == "exited" and any(r["signals"] for r in owned.records.values()):
                termination = "owned_descendants_after_exit"
            if process is not None:
                process.wait(timeout=2)
            owned.refresh()
            tree_receipt = owned.receipt()
            if not tree_receipt["all_owned_terminated"]:
                errors.append("OwnedProcessTerminationUnproven")
        except BaseException as error:
            errors.append(type(error).__name__)
        finally:
            try:
                owned.close()
            except OSError as error:
                errors.append(type(error).__name__)
        for number, handler in previous.items():
            signal.signal(number, handler)
        for stream in streams:
            try:
                stream.flush()
                os.fsync(stream.fileno())
            except OSError as error:
                errors.append(type(error).__name__)
            finally:
                try:
                    stream.close()
                except OSError as error:
                    errors.append(type(error).__name__)
    pins = {}
    for key, path in {**{k: capture_directory / v for k, v in CAPTURE_FILES.items()},
                      "stdout": output / "stdout.bin", "stderr": output / "stderr.bin"}.items():
        try:
            pins[key] = file_pin(path)
        except OSError as error:
            pins[key] = None
            errors.append(type(error).__name__)
    receipt = dict(schema=SCHEMA, status="PROCESS_TERMINATION_OBSERVED", termination=termination,
                   process_pid=None if process is None else process.pid,
                   process_exit_code=None if process is None else process.returncode,
                   collector_sha256=code_pin["sha256"], automatic_retry=False,
                   owner_io_errors=errors, process_tree=tree_receipt, files=pins)
    write_new(output / "owner.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-directory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout-seconds", required=True, type=float)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    receipt = observe(command, args.capture_directory, args.output, args.timeout_seconds)
    print(json.dumps(receipt, sort_keys=True))
    return 0 if receipt["termination"] == "exited" and receipt["process_exit_code"] == 0 and not receipt["owner_io_errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
