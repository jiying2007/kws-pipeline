"""Sample-index alignment, reset and failure detection for the R5 pair."""
import importlib.util
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.codex_assets import npu_pcm as pcm


class PairTest(unittest.TestCase):
    samples = [("full", 1, bytes(1440)), ("noise", 0, bytes(800))]

    def test_clock_and_reset(self):
        self.assertEqual(list(pcm.schedule(self.samples)), [(0, 720), (1, 400)])
        self.assertEqual(struct.unpack_from("<III", pcm.encode(self.samples)), (0x354d4350, 2, 720))
        a = dict(epoch=1, events=[[[1, 720]], []])
        b = dict(epoch=2, events=[[], [[2, 400]]])
        with self.assertRaises(ValueError):
            pcm.compare(self.samples, a, b)
        b["epoch"] = 1
        out = pcm.compare(self.samples, a, b)
        self.assertEqual(out["full"]["ipu"]["strict"], [1, 0])
        self.assertEqual(out["noise"]["r1"]["negative_events"], 1)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "optional numpy")
    def test_trace(self):
        text = ("T 10\nE 0 1 720\nA 0 720 10 5\nB 0 720 1 2 3 4\nD 0 2\n"
                "A 1 400 10 5\nB 1 400 1 2 40000001 4\nD 1 1\n")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"trace"
            path.write_text(text)
            out = pcm.read_trace(path, self.samples, True)
            self.assertEqual(out["late_chunks"], [[1, 400]])
            self.assertEqual(out["invokes"], 2)
            self.assertAlmostEqual(out["cpu_pct"], 1800/(62500*1120))
            for wrong in ("D 1 2", "E 0 1 719", "B 1 400 1 2 3 4"):
                path.write_text(text + wrong + "\n")
                with self.assertRaises(ValueError):
                    pcm.read_trace(path, self.samples, True)
            for orig, replacement in (("A 1 400 10 5\n", ""), ("B 1 400", "B 1 399"),
                                      ("E 0 1 720", "E 0 1 719"), ("D 1 1", "D 1 2")):
                path.write_text(text.replace(orig, replacement))
                with self.assertRaises(ValueError):
                    pcm.read_trace(path, self.samples, True)
