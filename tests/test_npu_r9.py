import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.codex_assets import npu_r7_review as review, npu_r9_distill as kd, npu_pcm
from tools.codex_assets.npu_r9_stress import compare_events


class ChallengeTest(unittest.TestCase):
    def test_equal_totals_can_hide_new_false_alarms(self):
        a = [dict(pcm=str(i), name="stress", label=k, events=[[1, 1]] if i%2 else [])
             for i, k in enumerate((0, -1, 1, 1))]
        b = [dict(r, events=[] if r["events"] else [[1, 1]]) for r in a]
        self.assertEqual(compare_events(a, b),
                         dict(new_false=[0], removed_false=[1], recovered=[2], lost=[3]))
        with self.assertRaises(ValueError):
            compare_events(a, b[::-1])


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
class TargetTest(unittest.TestCase):
    def test_temporal_support_and_isolation(self):
        import torch
        x = torch.zeros(15, 33, 5)
        x[..., 0] = 1
        a, b = x.clone(), x.clone()
        a[5, :, 0], a[5, :, 1] = 0, 1
        b[10:12, :, 0], b[10:12, :, 1] = 0, 1
        lengths = torch.full((33,), 15)
        labels = torch.ones(33, dtype=torch.long)
        labels[31], labels[32] = 2, 0
        for mode in ("mean", "aligned", "prefix"):
            y, valid = kd.target(torch, [x, a, b], lengths, labels, mode)
            self.assertTrue(valid.all())
            self.assertTrue(torch.allclose(y.sum(-1), torch.ones_like(y[..., 0])))
            self.assertTrue(torch.equal(y[:, :30], x[:, :30]))
            self.assertTrue(torch.equal(y[:, 32], x[:, 32]))
            self.assertEqual(y[10, 30, 1].item(), .25 if mode == "mean" else .5)
            self.assertEqual(y[11, 30, 1].item(), .25 if mode == "mean" else 0.)
            if mode == "prefix":
                self.assertTrue(torch.equal(y[:, 31], x[:, 31]))
        with self.assertRaises(ValueError):
            kd.target(torch, [x, a, b], lengths, labels, "unknown")
        with self.assertRaises(ValueError):
            kd.target(torch, [x, a, b], lengths, labels*0, "aligned")

    def test_masked_teacher(self):
        import torch
        x = torch.zeros(10, 31, 5)
        x[..., 0] = 1
        a, b = x.clone(), x.clone()
        a[8, :, 0], a[8, :, 1] = 0, 1
        b[6, :, 0], b[6, :, 1] = 0, 1
        y, valid = kd.target(torch, [x, a, b], torch.full((31,), 7),
                             torch.ones(31, dtype=torch.long), "aligned")
        self.assertFalse(valid[7:].any())
        self.assertEqual(y[6, 30, 1].item(), 0)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "optional numpy")
class ClockTest(unittest.TestCase):
    def test_legacy_and_q7_decomposition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cpu, ipu = root/"pair-r1.trace", root/"pair.trace"
            cpu.write_text("T 5\nB 0 720 0 1000 1500 300\n")
            for tag, suffix in (("Q", ""), ("Q7", " 32")):
                ipu.write_text(f"T 5\n{tag} 0 400 1 0 50 60 0{suffix}\n"
                               f"{tag} 0 720 1 2 80 40000001 30000000{suffix}\nS 10 100\n")
                hashes = {p.name: npu_pcm.sha(p.read_bytes()) for p in (ipu, cpu)}
                (root/"capture.json").write_text(json.dumps({"device_sha256": hashes}))
                with patch.object(npu_pcm, "corpus", return_value=[("full", 1, bytes(1440))]):
                    row = review.late_blocks(root, "pair")["ipu"][0]
                self.assertEqual(row["remainder_ns"], 9999921)
                if suffix:
                    self.assertEqual((row["producer_ns"], row["handoff_ns"]), (32, 48))
                else:
                    self.assertNotIn("producer_ns", row)
