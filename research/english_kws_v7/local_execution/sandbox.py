"""Actual Linux namespace capability fixture, with a fixed harmless worker.

The only callable launcher creates its own new decoy files. It has no arbitrary
worker command, training path, protected-data input, environment inheritance, or
fallback to cwd/chmod isolation. A failed namespace setup is a failed capability
test. Production training integration remains disabled and unimplemented.
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import sysconfig

from .identity import canonical, need, sha
from .ledger import fsync_directory, regular_tree_path, write_new

NAMESPACES = ("user", "mnt", "net", "pid", "ipc", "uts")


def _pin(path):
    raw = Path(path).read_bytes()
    return {"bytes": len(raw), "sha256": sha(raw)}


def fixture_runtime():
    """Inventory the currently executing stdlib Python, not the old GH runtime."""
    python = Path(sys.executable).resolve(strict=True)
    stdlib = Path(sysconfig.get_path("stdlib")).resolve(strict=True)
    need(python.is_file() and stdlib.is_dir() and (stdlib / "os.py").is_file(), "ACTUAL_STDLIB_RUNTIME")
    python_name = f"python{sys.version_info.major}.{sys.version_info.minor}"
    needed = subprocess.run(["/usr/bin/ldd", str(python)], env={"PATH": "/usr/bin:/bin"},
                            check=False, capture_output=True, timeout=10)
    need(needed.returncode == 0 and b"not found" not in needed.stdout, "COMPLETE_ACTUAL_PYTHON_DYNAMIC_LIBRARIES")
    libs = sorted(set(re.findall(r"(?:=>\s+)?(/[^\s]+)\s+\(", needed.stdout.decode("utf-8"))))
    need(libs, "EXPLICIT_RUNTIME_LOADER_AND_LIBRARIES")
    # Mount only actual stdlib top-level entries; never mount site-packages, a
    # venv prefix, /usr, /opt, /home or the workspace as a general directory.
    entries = [p for p in sorted(stdlib.iterdir()) if p.name not in ("site-packages", "dist-packages", "__pycache__")]
    inventory = []
    for entry in entries:
        need(not entry.is_symlink() and (entry.is_file() or entry.is_dir()), "REGULAR_STDLIB_ENTRY")
        for path in ([entry] if entry.is_file() else sorted(entry.rglob("*"))):
            need(not path.is_symlink(), "NO_STDLIB_SYMLINK_ESCAPE")
            if path.is_file():
                inventory.append({"path": path.relative_to(stdlib).as_posix(), **_pin(path)})
    mount_specs = [{"source": str(python), "destination": "/runtime/bin/" + python_name, **_pin(python)}]
    for lib in libs:
        actual = Path(lib).resolve(strict=True)
        need(actual.is_file(), "ACTUAL_LOADER_FILE")
        mount_specs.append({"source": str(actual), "destination": lib, **_pin(actual)})
    return {"python_version": sys.version.split()[0], "python_name": python_name,
            "stdlib_root": str(stdlib), "stdlib_entries": [str(p) for p in entries],
            "stdlib_inventory": inventory, "stdlib_inventory_sha256": sha(canonical(inventory)),
            "file_mounts": mount_specs, "ldd_stdout_sha256": sha(needed.stdout),
            "not_a_claim_of_old_GH_runtime_equivalence": True}


def _command(root, runtime):
    bwrap = Path("/usr/bin/bwrap")
    unshare = Path("/usr/bin/unshare")
    need(bwrap.is_file() and unshare.is_file(), "NAMESPACE_TOOLS_REQUIRED_NO_WEAK_FALLBACK")
    # The outer mandatory net namespace intentionally leaves loopback DOWN.
    # bubblewrap's net setup tries a NETLINK_ROUTE operation that this host
    # rejects. Do not enable that operation or fall back to the host network.
    # bubblewrap inherits this already private net namespace; the fixed worker
    # must independently verify that it differs from the original parent's.
    argv = [str(unshare), "--user", "--map-root-user", "--net", "--", str(bwrap)]
    # bubblewrap always creates a separate mount namespace. Other required
    # namespaces use mandatory flags, never --*-try or --share-net.
    argv += ["--unshare-user", "--unshare-ipc", "--unshare-pid", "--unshare-uts",
             "--disable-userns", "--assert-userns-disabled", "--die-with-parent", "--new-session",
             "--cap-drop", "ALL", "--clearenv", "--proc", "/proc", "--dev", "/dev",
             "--tmpfs", "/tmp", "--tmpfs", "/input", "--tmpfs", "/app", "--dir", "/output",
             "--tmpfs", "/runtime", "--dir", "/runtime/bin", "--dir", "/runtime/lib",
             "--dir", "/runtime/lib/" + runtime["python_name"]]
    for spec in runtime["file_mounts"]:
        need(_pin(spec["source"]) == {k: spec[k] for k in ("bytes", "sha256")}, "RUNTIME_BYTES_BEFORE_SPAWN")
        argv += ["--ro-bind", spec["source"], spec["destination"]]
    for entry in runtime["stdlib_entries"]:
        argv += ["--ro-bind", entry, "/runtime/lib/" + runtime["python_name"] + "/" + Path(entry).name]
    argv += ["--ro-bind", str(root / "candidate" / "candidate.json"), "/input/candidate.json",
             "--ro-bind", str(root / "code" / "fixture_worker.py"), "/app/fixture_worker.py",
             "--ro-bind", str(root / "code" / "config.json"), "/app/config.json",
             "--bind", str(root / "output"), "/output", "--remount-ro", "/input",
             "--remount-ro", "/app", "--remount-ro", "/runtime", "--remount-ro", "/",
             "--chdir", "/output", "--", "/runtime/bin/" + runtime["python_name"],
             "-I", "-S", "-B", "/app/fixture_worker.py", "/app/config.json"]
    return argv


def run_file_fixture(directory):
    """Execute only freshly created harmless files; preserve all actual failures."""
    root = regular_tree_path(directory)
    need(root.parent.is_dir(), "EXISTING_FIXTURE_PARENT")
    root.mkdir(mode=0o700, exist_ok=False)
    fsync_directory(root.parent)
    for name in ("candidate", "private", "code", "output"):
        (root / name).mkdir(mode=0o700)
    worker = Path(__file__).with_name("fixture_worker.py").read_bytes()
    write_new(root / "code" / "fixture_worker.py", worker)
    write_new(root / "candidate" / "candidate.json", canonical({"candidate": "VOSEN", "fixture": True, "values": [1, 2, 3]}) + b"\n")
    forbidden = {}
    for name in ("full_packet", "other_candidate", "protected_g5_decoy", "parent_credential"):
        path = root / "private" / (name + ".txt")
        write_new(path, ("FIXTURE ONLY: " + name + "\n").encode())
        forbidden[name] = str(path)
    forbidden["original_host_candidate_path"] = str(root / "candidate" / "candidate.json")
    before = {name: _pin(path) for name, path in forbidden.items()}
    parent_namespaces = {name: os.readlink("/proc/self/ns/" + name) for name in NAMESPACES}
    runtime = fixture_runtime()
    write_new(root / "RUNTIME.json", canonical(runtime) + b"\n")
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0)); listener.listen(1)
    secret_fd = os.open(forbidden["parent_credential"], os.O_RDONLY | os.O_NOFOLLOW)
    high_fd = fcntl.fcntl(secret_fd, fcntl.F_DUPFD_CLOEXEC, 200)
    os.close(secret_fd)
    process = None
    failure = None
    try:
        config = {"purpose": "fixture-only", "parent_namespaces": parent_namespaces,
                  "forbidden_paths": forbidden, "parent_port": listener.getsockname()[1], "parent_secret_fd": high_fd}
        write_new(root / "code" / "config.json", canonical(config) + b"\n")
        argv = _command(root, runtime)
        write_new(root / "STARTED.json", canonical({"schema": "kws-v7-namespace-fixture-started-v1",
            "purpose": "fixture-only", "argv": argv, "runtime_sha256": sha(canonical(runtime) + b"\n"),
            "bwrap": _pin("/usr/bin/bwrap"), "unshare": _pin("/usr/bin/unshare"), "worker_sha256": sha(worker),
            "raw_decoy_inputs": before, "actual_source_model_or_training_calls": 0}) + b"\n")
        with (root / "stdout.bin").open("xb") as stdout, (root / "stderr.bin").open("xb") as stderr:
            try:
                process = subprocess.Popen(argv, stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL,
                    env={"PATH": "/usr/bin:/bin", "KWS_PARENT_CREDENTIAL_FIXTURE": "FIXTURE_NOT_A_REAL_CREDENTIAL"},
                    close_fds=True, start_new_session=True)
                process.wait(timeout=15)
            except BaseException as error:
                failure = type(error).__name__
                if process is not None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=5)
            finally:
                stdout.flush(); os.fsync(stdout.fileno())
                stderr.flush(); os.fsync(stderr.fileno())
        fsync_directory(root)
    finally:
        os.close(high_fd)
        listener.close()
    unchanged = all(_pin(forbidden[name]) == value for name, value in before.items())
    stdout_raw = (root / "stdout.bin").read_bytes()
    result = None
    if process is not None and process.returncode == 0 and failure is None:
        result = json.loads(stdout_raw)
        need(result["purpose"] == "fixture-only" and result["source_model_or_training_calls"] == 0,
             "FIXTURE_RESULT_ONLY")
    passed = bool(result is not None and unchanged
                  and all(result["namespace_differences"].values())
                  and all(result["blocked_reads"].values()) and all(result["readonly_writes"].values())
                  and all(result["network"].values()) and result["parent_environment_credentials_absent"]
                  and result["candidate_read_succeeded"] and result["output_write_succeeded"])
    receipt = {"schema": "kws-v7-namespace-fixture-review-v1", "purpose": "fixture-only",
               "status": "PASS_ACTUAL_FILE_AND_NETWORK_ISOLATION" if passed else "FAIL_ACTUAL_ISOLATION_CAPABILITY",
               "exit_code": process.returncode if process is not None else None, "failure": failure,
               "stdout": _pin(root / "stdout.bin"), "stderr": _pin(root / "stderr.bin"),
               "result": result, "all_decoy_inputs_unchanged": unchanged,
               "source_model_training_calls": 0, "sudo_or_escalation": False,
               "training_authority": False}
    write_new(root / "RESULT.json", canonical(receipt) + b"\n")
    return receipt
