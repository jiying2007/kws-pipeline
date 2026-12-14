import contextlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_process_window as window


def stat(pid, parent, name, start):
    fields = ["0"]*24
    fields[:4] = [str(pid), f"({name})", "S", str(parent)]
    fields[13:15] = ["15", "7"]
    fields[19] = "10"
    fields[21:24] = [str(start), "123000", "800"]
    return " ".join(fields)


class ProcessWindow(unittest.TestCase):
    def test_process(self):
        line = stat(44, 42, "prog_pcr02", 123)
        key, row = window.process(line, 44, "prog_pcr02")
        self.assertEqual(key, (44, 123, 42))
        self.assertEqual(row, dict(cpu_ticks=22, threads=10, rss_pages=800, state="S"))
        for bad in (line.replace(" S ", " Z "), line.replace("pcr02", "other"), line[:40]):
            with self.assertRaises(ValueError):
                window.process(bad, 44, "prog_pcr02")
        for bad in ("1", "../2", "2/comm", "0", "-2", "4194305"):
            with self.assertRaises(ValueError):
                window.pid_value(bad)

    def test_sync_paths_and_redaction(self):
        data = {44: stat(44, 42, "prog_pcr02", 123), 42: stat(42, 41, "prog_daemon", 112),
                41: stat(41, 1, "prog_daemon", 101)}
        def pull(cmd, **kwargs):
            self.assertEqual(cmd[:4], ["adb", "-s", "fixture", "pull"])
            pid = int(cmd[4].split("/")[2])
            self.assertEqual(cmd[4], f"/proc/{pid}/stat")
            if cmd[5:-1]:
                self.assertEqual(pid, 44)
                self.assertEqual(cmd[5:-1], ["/proc/uptime", "/proc/meminfo", "/proc/loadavg"])
            directory = Path(cmd[-1])
            (directory/"stat").write_text(data[pid])
            if cmd[5:-1]:
                (directory/"uptime").write_text("32.0 1")
                (directory/"meminfo").write_text("MemAvailable: 1234 kB")
                (directory/"loadavg").write_text("2.30 1 1")
        with patch.object(window.subprocess, "run", side_effect=pull):
            chain, row = window.sample("fixture", 44)
            self.assertEqual(chain[-1], (41, 101, 1))
            self.assertEqual(row["available_kib"], 1234)
            end = dict(row, uptime=47, cpu_ticks=41)
            summary = window.summarize([row, end])
            self.assertEqual(summary["cpu_ticks"], 19)
            self.assertEqual(summary["elapsed_device_s"], 15)
            self.assertNotIn("pid", summary)
            for bad in (row, dict(end, cpu_ticks=1)):
                with self.assertRaises(ValueError):
                    window.summarize([row, bad])

    def test_mid_sample_restart(self):
        reads = [dict(stat=stat(44, 42, "prog_pcr02", 123), uptime="42",
                      meminfo="MemAvailable: 100 kB", loadavg="1.0"),
                 dict(stat=stat(42, 41, "prog_daemon", 112)),
                 dict(stat=stat(41, 1, "prog_daemon", 101)),
                 dict(stat=stat(44, 42, "prog_pcr02", 128))]
        with patch.object(window, "read_files", side_effect=reads):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                window.sample("fixture", 44)

    def test_reused_pid_does_not_merge_samples(self):
        args = ["tool", "--serial", "fixture", "--pid", "44", "--samples", "2"]
        for second in ([(44, 124, 42)], [(44, 123, 40)], OSError("private")):
            with patch("sys.argv", args), patch.object(window.time, "sleep"), \
                    patch.object(window, "sample", side_effect=[
                        ([(44, 123, 42)], {}), second if isinstance(second, Exception) else (second, {})]), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(window.main(), 1)
                report = json.loads(output.getvalue())
                self.assertFalse(report["complete"])
                self.assertEqual(report["samples"], 1)
                self.assertNotIn("private", output.getvalue())
