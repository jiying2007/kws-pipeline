"""R3 training and lowering contracts, no board or vendor imports."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.codex_assets import npu_ctc_r3, npu_iford, npu_iford_build, npu_lower, npu_tcn, npu_ptq


class VendorLogTest(unittest.TestCase):
    def test_zero_exit_dilation_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory)/"output.img"
            check = npu_iford_build.verify_output
            with self.assertRaisesRegex(RuntimeError, "missing artifact"):
                check(0, "", artifact)
            artifact.write_bytes(b"fixture")
            for code, msg in [(0, "[Error] [3022] Dilation limit"), (0, "[fatal]"), (1, "")]:
                with self.assertRaisesRegex(RuntimeError, "vendor step failed"):
                    check(code, msg, artifact)
            check(0, "Run Offline OK", artifact)


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in
                         ("numpy", "torch", "onnx", "onnxruntime")), "optional ML stack")
class R3Test(unittest.TestCase):
    def test_wide_host_only(self):
        import torch
        from research.direct_fit.runner import paired_models
        from research.direct_kws.model import DirectKWSSpec
        spec = DirectKWSSpec(192, (3,)*7, (1, 2, 4, 8, 16, 32, 64))
        model = paired_models(spec, 123, torch)["ctc"].eval()
        x = torch.randn(16, 9, 32)
        pred = npu_ctc_r3.forward_streams(torch, model, x)
        with torch.no_grad():
            self.assertTrue(torch.allclose(pred, model(x), atol=1e-5))
        pred.sum().backward()
        self.assertTrue(torch.isfinite(model.in_proj.weight.grad).all())
        graph = npu_tcn.export_graph(torch, model, 2)
        with self.assertRaises(ValueError):
            npu_ptq.packed_graph(graph)
        packed = npu_ptq.packed_graph(graph, 192)
        self.assertEqual(npu_ptq.session(packed).get_inputs()[1].shape, [1, 192, 1, 254])

    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)

    def test_grouped_lengths_and_tail_gradient(self):
        import torch
        x = torch.arange(10.).reshape(5, 2, 1).requires_grad_()
        y, lengths = npu_ctc_r3.temporal_mean(x, torch.tensor([5, 3]), 4)
        self.assertEqual(lengths.tolist(), [2, 1])
        self.assertEqual(y[..., 0].tolist(), [[3., 3.], [8., 0.]])
        y.sum().backward()
        self.assertEqual(x.grad[-1, :, 0].tolist(), [1., 0.])
        with self.assertRaises(ValueError):
            npu_ctc_r3.temporal_mean(x, torch.tensor([6, 3]), 4)

    def test_sparse_hints_ignore_padding_and_reject_silence(self):
        import torch
        tokens = [3, 4, 3, 4]
        pcm = bytes(6400) + b"\x01\x10"*12000 + bytes(6400)
        h = npu_ctc_r3.weak_centres(torch, [(None, None, pcm, 2, tokens)], 70)
        self.assertEqual(h[h != -100].tolist(), [x for x in tokens for _ in range(3)])
        self.assertTrue((h[:8] == -100).all() and (h[50:] == -100).all())
        with self.assertRaises(ValueError):
            npu_ctc_r3.weak_centres(torch, [(None, None, bytes(8000), 2, tokens)], 70)

    def test_sensitivity_is_paired(self):
        import torch
        from tools.codex_assets.npu_stress import variants
        pcm = b"\x01\x10"*16000
        a, b = (dict(variants(torch, pcm, 73)) for _ in range(2))
        self.assertEqual(len(a["prefix_510ms"]), 24160)
        self.assertTrue(torch.equal(a["original"], a["prefix_510ms"][8160:]))
        self.assertTrue(torch.equal(a["white_20dB"], b["white_20dB"]))
        self.assertAlmostEqual(float(a["original"].norm() /
                                     (a["white_20dB"]-a["original"]).norm()), 10, places=4)
        self.assertLess(len(a["rate_105"]), len(a["original"]))
        self.assertGreater(len(a["rate_95"]), len(a["original"]))

    def test_training_and_port_abi(self):
        import torch
        import numpy as np
        from research.direct_fit.runner import paired_models
        from research.direct_kws.model import DirectKWSSpec
        spec = DirectKWSSpec(64, (3,)*7, (1, 2, 4, 8, 16, 32, 64))
        model = paired_models(spec, 123, torch)["ctc"]
        batch = (torch.randn(2, 27, 32), torch.tensor([25, 27]), torch.tensor([1, 0]),
                 torch.tensor([1, 2, 3, 4, 4, 3, 4]), torch.tensor([4, 3]))
        model, losses = npu_ctc_r3.train(torch, model, batch, 123, 2, 4, True)
        self.assertTrue(np.isfinite(losses).all())
        packed = npu_ptq.packed_graph(npu_tcn.export_graph(torch, model, 2))
        with self.assertRaises(ValueError):
            npu_lower.lower(npu_ptq.packed_graph(npu_tcn.export_graph(torch, model, 4)))
        compact = npu_lower.lower(packed)
        with self.assertRaises(ValueError):
            npu_lower.lower(compact)

        class NHWC:
            def __init__(self):
                self.session = npu_ptq.session(compact)
                self.feeds = {}

            def set_input(self, i, data):
                self.feeds[("features", "history")[i]] = data.transpose(0, 3, 1, 2)

            def invoke(self):
                self.result = self.session.run(None, self.feeds)

            def get_output(self, i):
                return self.result[i].transpose(0, 2, 3, 1)

        ref, sim = npu_ptq.session(packed), NHWC()
        x = np.random.default_rng(17).normal(size=(289, 32)).astype(np.float32)
        for _ in range(2):
            steps = list(npu_iford.feedback(sim, ref, x))
            self.assertFalse(steps[0][0][1].any())
            self.assertTrue(steps[-1][0][1].any())
            self.assertEqual(sum(len(row[1]) for row in steps), len(x))
            self.assertLess(max(s[3] for s in steps), 2e-5)
            for _, actual, expected, _ in steps:
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)


if __name__ == "__main__":
    unittest.main()
