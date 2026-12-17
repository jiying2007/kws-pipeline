import importlib.util
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("numpy", "torch")), "research environment")
class Gate48(unittest.TestCase):
    def test_order_reset_and_chunks(self):
        import numpy as np
        from tools.codex_assets.iford_replay48 import soft_path
        for k, ids in enumerate(((1, 2, 3, 4), (3, 4, 3, 4))):
            q = np.zeros((2, 10, 5))
            for t, idx in enumerate(ids, 8):
                q[t // 10, t % 10, idx] = 1.
            out = soft_path(q)
            self.assertEqual(out[1, k], 1.)
            self.assertEqual(out[1, 1-k], 0.)
            self.assertFalse(out[0].any())
            self.assertFalse(soft_path(q[1:]).any())

    def test_no_same_frame_reuse_or_bad_input(self):
        import numpy as np
        from tools.codex_assets.iford_replay48 import soft_path
        q = np.zeros((1, 10, 5))
        q[0, :3, 1:] = .25
        self.assertFalse(soft_path(q).any())
        for bad in (np.nan, -1., 1.1):
            q[0, 0, 0] = bad
            with self.assertRaises(ValueError):
                soft_path(q)

    def test_weak_evidence_accumulates(self):
        import numpy as np
        from tools.codex_assets.iford_fusion43 import sequence_scores
        from tools.codex_assets.iford_replay48 import soft_path
        q = np.zeros((1, 10, 5))
        for i in range(4):
            q[0, i*2:i*2+2, i+1] = .4
        self.assertLess(sequence_scores(q)[0, 0], .65)
        self.assertGreater(soft_path(q)[0, 0], .65)
