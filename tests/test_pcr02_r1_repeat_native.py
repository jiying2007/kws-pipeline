from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

from tools.codex_assets import pcr02_r1_repeat_native as native


class SpectrumChecks(unittest.TestCase):
    def test_reject_decision_change_and_arm_drift(self):
        host = dict(scores="a", joint_changes=[])
        other = dict(scores="b", joint_changes=[])
        native.verify([host, other, host], True)
        with self.assertRaises(ValueError):
            native.verify([host, other], True)
        with self.assertRaises(ValueError):
            native.verify([host, dict(other, joint_changes=["clip"])], False)


@unittest.skipUnless(shutil.which("cc"), "native C compiler unavailable")
class NativeRepeat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name) / "study"
        src = Path(__file__).resolve().parents[1] / "integration/pcr02/r1_repeat_study.c"
        subprocess.run(["cc", "-std=c11", "-O2", "-ffp-contract=off", "-Wall", "-Werror",
                        src, "-lm", "-o", cls.exe], check=True, cwd=tmp.name)

    def test_extrema_wrap_and_reset(self):
        pcm = struct.pack("<hh", -32768, 32767) * 4800
        direct = native.record(pcm * 2, 9600, 19200)
        rotated = native.record(bytes(34) + pcm + bytes(782) + pcm, 9617, 19608)
        data = direct + rotated + direct
        cases = [("same", 1., 1.)] * 3
        result = native.compare([self.exe], data, cases, True)
        self.assertLess(result["maximum_error"], 1e-10)
        self.assertEqual(result["joint_changes"], [])

    def test_incomplete_and_silent_records(self):
        with self.assertRaises(ValueError):
            native.record(bytes(19200), 9600, 9800)
        for data, code in ((b"x", 3), (struct.pack("<II", 9600, 9600), 3),
                           (struct.pack("<II", 9600, 12000) + bytes(512), 3),
                           (struct.pack("<II", 9600, 12000) + bytes(24000), 4)):
            run = subprocess.run([self.exe], input=data, capture_output=True, timeout=5)
            self.assertEqual(run.returncode, code)
            self.assertEqual(len(run.stdout.splitlines()), 1)
