"""Small CPU fixtures, no downloaded audio or SDK required."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.codex_assets import npu_pair as pair, npu_ptq as ptq, npu_tcn as tcn


class DataTest(unittest.TestCase):
    def test_wrong_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "catalog.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "content mismatch"):
                pair.corpus(Path(tmp))

    def test_changed_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "model"
            f.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                pair.bound(f, pair.sha(b"right"))


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in
                         ("torch", "onnx", "numpy", "onnxruntime")), "optional ML runtime")
class NumericTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)
        sys.path.insert(0, str(ROOT / "training"))

    def test_ctc_sequence(self):
        import numpy as np
        for tokens, expected in (([1, 1, 0, 2, 3, 4], 1), ([3, 4, 3, 4], 2),
                                 ([1, 2, 1, 2], 0), ([0, 4, 3, 4], 0), ([0], 0)):
            self.assertEqual(pair.decide("ctc", np.eye(5)[tokens]), expected)

    def test_continuous_decoders(self):
        import numpy as np
        from tools.codex_assets.npu_events import events
        self.assertEqual(events("direct", np.eye(3)[[1, 1]]*10), [])
        self.assertEqual(events("direct", np.eye(3)[[1, 1, 1, 1, 0, 2, 2, 2]]*10),
                         [(2, 1), (7, 2)])
        self.assertEqual(events("ctc", np.eye(5)[[1, 1, 0, 2, 3, 4]]*10), [(5, 1)])

    def test_background_excludes_positive(self):
        import torch
        negative = (None, None, bytes(800), 0, [])
        positive = (None, None, b"invalid", 1, [])
        with self.assertRaises(ValueError):
            pair.background_stream(torch, [positive, negative])
        result = pair.background_stream(torch, [negative, positive, negative])
        self.assertEqual(tuple(result.shape), (1, 52, 32))
        self.assertEqual(result.abs().max().item(), 0)

    def test_wrong_topology(self):
        import torch
        model, _ = tcn.load_source(torch, "direct", None)
        with self.assertRaisesRegex(ValueError, "ABI mismatch"):
            ptq.packed_graph(tcn.export_graph(torch, model, 2))

    def test_eof_and_context(self):
        import torch
        def batch(n):
            return pair.acoustic(torch, [(None, None, bytes(n*2), 1, [1, 2, 3, 4])])
        self.assertEqual(int(batch(74240)[1][0]), 232)
        self.assertEqual(int(batch(400)[1][0]), 1)
        with self.assertRaises(ValueError):
            batch(400 + 254*320 + 1)

    def test_packed_feedback(self):
        import numpy as np
        import torch
        from research.direct_fit.runner import paired_models
        from research.direct_kws.model import DirectKWSSpec
        spec = DirectKWSSpec(64, (3,)*7, (1, 2, 4, 8, 16, 32, 64))
        batch = (torch.randn(3, 19, 32), torch.tensor([17, 18, 19]),
                 torch.tensor([1, 2, 0]), torch.tensor([1, 2, 3, 4, 3, 4, 3, 4, 4, 3, 4]),
                 torch.tensor([4, 4, 3]))
        for arm, model in paired_models(spec, 1212, torch).items():
            if arm == "direct":
                pair.fit(torch, model, arm, batch, 2, "contrast",
                         background=torch.zeros(1, 31, 32), terminal_span=5)
            else:
                with self.assertRaisesRegex(ValueError, "invalid terminal span"):
                    pair.fit(torch, model, arm, batch, 2, "contrast", terminal_span=5)
                pair.fit(torch, model, arm, batch, 2, "contrast")
            graph = tcn.export_graph(torch, model, 2)
            packed = ptq.packed_graph(graph)
            runner = ptq.session(packed)
            self.assertEqual(len(runner.get_inputs()), 2)
            seq = np.random.default_rng(13).standard_normal((261, 32)).astype("float32")
            feeds = []
            scores = ptq.replay(runner, seq, feeds, ptq.session(graph))
            self.assertTrue(np.any(feeds[-1]["history"]))
            np.testing.assert_array_equal(scores, ptq.replay(runner, seq))
            self.assertEqual(len(scores), len(seq))
            with tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp) / "probe.onnx"
                self.assertEqual(ptq.quantize(packed, feeds, target), 16)
                q = ptq.replay(ptq.session(target.read_bytes()), seq)
                self.assertEqual(scores.shape, q.shape)
                self.assertEqual(ptq.quantize(packed, feeds, Path(tmp) / "mixed.onnx",
                                              float_head=True), 15)


if __name__ == "__main__":
    unittest.main()
