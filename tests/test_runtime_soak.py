from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        output = pathlib.Path(td) / "soak.json"
        child = (
            "import os, time, threading, signal\n"
            "assert os.environ['KWS_SOAK_SESSION_ID'] == 'test-v7-candidate'\n"
            "def stop(*args):\n"
            "    time.sleep(0.10)\n"
            "    raise SystemExit(0)\n"
            "signal.signal(signal.SIGTERM, stop)\n"
            "threading.Thread(target=time.sleep, args=(10,), daemon=True).start()\n"
            "x = 0\n"
            "end = time.time() + 10\n"
            "while time.time() < end:\n"
            "    x += 1\n"
        )
        subprocess.check_call(
            [
                sys.executable,
                str(ROOT / "tools" / "collect_runtime_soak.py"),
                "--hours",
                "0.00005",
                "--sample-seconds",
                "0.02",
                "--output",
                str(output),
                "--session-id",
                "test-v7-candidate",
                "--command",
                sys.executable,
                "-c",
                child,
            ]
        )
        value = json.loads(output.read_text(encoding="utf-8"))
        assert value["session_id"] == "test-v7-candidate"
        assert value["schema_version"] == 3
        assert value["completed_requested_duration"] is True
        assert value["elapsed_seconds"] > 0
        assert abs(value["elapsed_hours"] - value["elapsed_seconds"] / 3600.0) < 1e-9
        assert value["elapsed_hours"] >= value["requested_hours"]
        assert value["initial_cpu_seconds"] is not None
        assert value["cpu_capacity_count"] >= 1
        assert value["cpu_percent_semantics"] == (
            "process_cpu_seconds / wall_seconds * 100"
        )
        assert value["max_rss_kib"] is not None and value["max_rss_kib"] > 0
        assert value["average_cpu_percent"] is not None
        assert 0 <= value["average_cpu_percent"]
        assert isinstance(value["samples"], list) and value["samples"]
        cpu_values = [row["cpu_seconds"] for row in value["samples"] if row["cpu_seconds"] is not None]
        assert cpu_values
        expected_cpu = (cpu_values[-1] - value["initial_cpu_seconds"]) / value["elapsed_seconds"] * 100.0
        assert value["max_thread_count"] == max(row["thread_count"] for row in value["samples"])
        assert value["max_thread_count"] == 2
        assert value["audio_seconds"] is None
        assert value["cpu_seconds_per_audio_second"] is None
        assert value["wall_seconds"] == value["samples"][-1]["elapsed_s"]
        assert value["process_cpu_seconds"] == cpu_values[-1] - value["initial_cpu_seconds"]
        assert abs(value["average_cpu_percent"] - expected_cpu) < 1e-9
        assert "monotonic_window" not in value
        child_clock = pathlib.Path(td) / "child-clock.json"
        cmd = [
            sys.executable, str(ROOT / "tools" / "collect_runtime_soak.py"),
            "--hours", "0.00006", "--sample-seconds", "0.02",
            "--output", str(output),
        ]
        invalid = subprocess.run(cmd + ["--clock-id", "captured-clock", "--command",
                                        sys.executable, "-c", "pass"], capture_output=True)
        assert invalid.returncode == 2 and b"requires" in invalid.stderr
        subprocess.check_call(
            cmd + [
                "--session-id", "test-v7-candidate", "--clock-id", "captured-clock",
                "--command", sys.executable, "-c",
                "import json, os, pathlib, sys, time; "
                "pathlib.Path(sys.argv[1]).write_text(json.dumps("
                "[os.environ['KWS_SOAK_SESSION_ID'], os.environ['KWS_SOAK_CLOCK_ID'], "
                "time.monotonic_ns()])); time.sleep(10)",
                str(child_clock),
            ]
        )
        captured = json.loads(output.read_text(encoding="utf-8"))
        child_session, child_id, child_ns = json.loads(child_clock.read_text(encoding="utf-8"))
        bounds = captured["monotonic_window"]
        assert child_session == captured["session_id"] == "test-v7-candidate"
        assert child_id == bounds["clock_id"] == "captured-clock"
        assert bounds["start_ns"] < child_ns < bounds["stop_ns"]
        assert captured["wall_seconds"] == (bounds["stop_ns"] - bounds["start_ns"]) / 1e9
    print("test_runtime_soak: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
