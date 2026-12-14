"""Host-only conversion and checkpoint tests. No speech training."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.codex_assets import npu_tcn as tcn


class TopologyTest(unittest.TestCase):
    def test_pair_budget(self):
        from research.direct_fit.data import validate_window
        spec = tcn.candidate()
        validate_window(spec, 137)
        self.assertEqual(spec.context_frames, 137)
        self.assertLessEqual(spec.backbone_spec().parameter_elements, 65536)
        self.assertEqual(spec.backbone_spec().cache_elements, 10880)


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in
                         ("torch", "onnx", "onnxruntime")), "optional host ML stack")
class HostTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from research.model_comparison.runner import runtime
        cls.rt = runtime(ROOT)
        cls.rt[0].set_num_threads(1)

    def test_chunk_and_reset(self):
        torch = self.rt[0]
        with torch.no_grad():
            for arm, classes in (("ctc", 5), ("direct", 3)):
                model, _ = tcn.load_source(torch, arm, None)
                for frames in (1, 2, 4):
                    graph = tcn.export_graph(torch, model, frames)
                    result = tcn.compare(torch, model, graph, frames, tcn.inputs(torch, None))
                    self.assertEqual(result["valid_frames"], 162)
                    self.assertEqual(result["ports"]["logits"], [1, classes, 1, frames])

    def test_trained_fixture(self):
        from research.direct_fit.runner import SCHEMA, digest, fit_pair
        from research.direct_fit.data import REUSE_PURPOSE
        torch = self.rt[0]
        spec = tcn.candidate()
        config = dict(schema=SCHEMA, input_mode="reviewed-manifests", registry_inputs=None,
                      development_only=True, manifests=["unused.jsonl"], tokens="unused.tokens",
                      evidence_dir=None, label_reuse_purpose=REUSE_PURPOSE,
                      coverage_mode="all-three-classes", direct_spec=spec.to_dict(),
                      window_frames=137, seed=17, epochs=1, max_paired_steps=3,
                      max_seconds=60, learning_rate=.001, chunk_frames=2,
                      direct_event=dict(thresholds=[.5, .5], min_consecutive_frames=1,
                                        cooldown_frames=2),
                      ctc_event=dict(thresholds=[.5, .5], max_frames=137, cooldown_frames=2))
        rng = torch.Generator().manual_seed(23)
        items = [(torch.randn(137, 32, generator=rng), torch.tensor(tokens, dtype=torch.long), i)
                 for i, tokens in enumerate(([], [1, 2, 3, 4], [3, 4, 3, 4]))]
        receipt = {"schema": "artificial-tensor-software-fixture-v1",
                   "recordings": [{"recording": str(i)} for i in range(3)]}
        receipt["data_sha256"] = digest(receipt)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "pair"
            result = fit_pair(items, receipt, config, run, ROOT, self.rt)
            self.assertEqual(result["optimizer_steps"], {"ctc": 3, "direct": 3})
            with torch.no_grad():
                for arm in ("ctc", "direct"):
                    model, meta = tcn.load_source(torch, arm, run / (arm + ".final.pt"))
                    self.assertEqual(meta["data_scope"], receipt["schema"])
                    graph = tcn.export_graph(torch, model, 2)
                    tcn.compare(torch, model, graph, 2, tcn.inputs(torch, None))
                for invalid in ("ctc.final.pt", "direct.initial.pt"):
                    with self.assertRaisesRegex(ValueError, "completed matching"):
                        tcn.load_source(torch, "direct", run / invalid)


if __name__ == "__main__":
    unittest.main()
