import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.codex_assets.npu_observer import timeline


class ConsumerTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("cc"), "Linux C11")
    def test_inflight_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/"observer"
            subprocess.run([sys.executable, "tools/gen_parameter_limits.py",
                            "configs/parameter-contract.json", tmp], cwd=ROOT, check=True)
            subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                            "-Iintegration/iford", "-Isrc", "-Iinclude", "-I"+tmp,
                            "tests/iford_observer_test.c", "integration/iford/observer.c",
                            "src/frontend.c", "-lm", "-pthread", "-o", exe], cwd=ROOT, check=True)
            subprocess.run([exe], cwd=tmp, timeout=10, check=True)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "optional numpy")
class ObserverTest(unittest.TestCase):
    def test_clock_tail_and_faults(self):
        samples = [("original", 1, bytes(1440)), ("reflection", 0, bytes(800))]
        raw = ("T 42\nQ 0 400 1 0 1 2 0\nE 0 1 720\nQ 0 720 2 2 1 40000001 5\n"
               "Q 1 400 1 1 2 9 3\nS 100 200\n")
        path = Mock(spec=Path)
        path.read_bytes.return_value = raw.encode()
        path.read_text.return_value = raw
        result = timeline(path, samples)
        self.assertEqual((result["peak"], result["misses"], result["packets"]), (2, 1, 3))
        self.assertEqual(result["events"], [[[1, 720]], []])
        self.assertIsNone(result["producer_handoff_ms"])
        split = "".join((line.replace("Q ", "Q7 ") + " 1" if line.startswith("Q ") else line)
                        + "\n" for line in raw.splitlines())
        path.read_text.return_value = split
        self.assertEqual(timeline(path, samples)["producer_handoff_ms"][1][-1], 1e-6)
        for broken in (split.replace("Q7 0 400 1 0 1 2 0 1", "Q 0 400 1 0 1 2 0"),
                       split.replace("1 2 0 1", "1 2 0 3"), split.replace("1 2 0 1", "1 2 0")):
            path.read_text.return_value = broken
            with self.assertRaises(ValueError):
                timeline(path, samples)
        for before, after in (("E 0", "E 1"), ("E 0 1 720", "E 0 1 719"),
                              ("Q 1 400", "Q 1 399"), ("2 2 1", "5 2 1"),
                              ("S 100 200", ""), ("40000001", "160000001"),
                              ("Q 0 400 1 0 1 2 0\n", "")):
            path.read_text.return_value = raw.replace(before, after)
            with self.assertRaises(ValueError):
                timeline(path, samples)
