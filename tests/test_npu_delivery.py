"""Standalone kit checks without the vendor SDK or board."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.codex_assets import npu_delivery as kit


class DeliveryTest(unittest.TestCase):
    def test_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "lifecycle"
            subprocess.run([sys.executable, "-B", "tools/gen_parameter_limits.py",
                            "configs/parameter-contract.json", tmp], cwd=kit.ROOT, check=True)
            subprocess.run(["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                            "-Iintegration/iford", "-Isrc", "-Iinclude", "-I" + tmp,
                            "tests/iford_sdk_stub.c", "integration/iford/observer.c",
                            "src/frontend.c", "-lm", "-pthread", "-o", exe],
                           cwd=kit.ROOT, check=True)
            subprocess.run([exe], timeout=5, check=True)

    def test_bad_model(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(kit, "ROOT", Path(tmp)):
            path = Path(tmp) / kit.ASSETS["compact.img"][0]
            path.parent.mkdir(parents=True)
            path.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "identity mismatch: compact.img"):
                list(kit.assets())

    def test_trace(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(kit, "ROOT", Path(tmp)), \
                patch.object(kit, "verify"):
            (Path(tmp) / "smoke.pcm5").write_bytes(struct.pack("<III", 0x354d4350, 1, 720)
                                                    + bytes(1440))
            path = Path(tmp) / "smoke.trace"
            valid = "T 5\nQ7 0 400 1 0 2 3 0 1\nQ7 0 720 1 2 2 5 2 1\nS 3 4\n"
            path.write_text(valid)
            self.assertEqual(kit.trace_check(path, "smoke")["blocks"], 1)
            for bad in [valid.replace("720", "719"), valid.replace("5 2 1", "5 0 1"),
                        valid.replace("5 2 1", "5 2 3"), valid.replace("S", "E 0 1 720\nS"),
                        valid.split("S")[0], valid + "S 3 4\n"]:
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    kit.trace_check(path, "smoke")
