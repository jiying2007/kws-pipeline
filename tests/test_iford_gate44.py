import importlib.util
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("numpy", "torch")), "research environment")
class Gate44(unittest.TestCase):
    def test_weak_repeat(self):
        import numpy as np
        from tools.codex_assets.iford_fusion44 import accumulated
        q = np.zeros((2, 10, 5))
        q[0, 8, 3] = q[0, 9, 4] = q[1, 1, 3] = 1.
        self.assertFalse(accumulated(q).any())
        q[1, 2, 4] = .1
        first = accumulated(q)
        q[1, 3, 4] = .1
        self.assertGreater(accumulated(q)[1, 1], first[1, 1])
        self.assertFalse(accumulated(q)[:, 0].any())
        q[1, 0, 1] = float("nan")
        with self.assertRaises(ValueError):
            accumulated(q)

    def test_temporal_agreement(self):
        import numpy as np
        from tools.codex_assets.iford_pair44 import support
        w = np.zeros((42, 3))
        w[:2, 1] = .9
        w[34:36, 2] = .3
        cache = {"20": [[0,0], [.01,.4]]}
        self.assertEqual(list(support(w, [20], cache)), [(20,2,.3,.4)])
        cache["20"][0][0] = .01
        self.assertFalse(list(support(w, [20], cache)))

    def test_precedence(self):
        from tools.codex_assets.iford_pair44 import combine
        self.assertEqual(combine({4:1, 30:2}, {4:2, 5:1}, {8:2, 9:2, 38:2}),
                         [[4,1],[8,2],[38,2]])

    def test_corroboration_is_causal(self):
        from tools.codex_assets.iford_pair44 import corroborated
        seq = [(1,2,.6,.34), (50,2,.45,.42)]
        windows = [(2,1,.8,.9), (16,2,.55,.57), (34,2,.7,.6)]
        self.assertEqual(list(corroborated(seq, windows)), [(16,2,.55,.34,.57)])
        self.assertEqual(list(corroborated(seq, [(48,2,.7,.6)])), [(50,2,.45,.42,.6)])

    def test_quant_reset(self):
        import numpy as np
        from tools.codex_assets.iford_quant44 import measure
        def run(x, cache):
            self.assertEqual(float(cache[0].max()), 0.)
            return [np.zeros((1,1,10,2601), np.float32), *[v+1 for v in cache]]
        report = measure(run, run, [np.ones((5,400)), np.ones((10,400))])
        self.assertEqual(report["frames"], 15)
        self.assertEqual(report["peak"], 0.)
        self.assertEqual(report["changed"], 0)
