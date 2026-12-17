import importlib.util
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("numpy","torch")), "research environment")
class Gate46Tests(unittest.TestCase):
    def test_actual_prefix(self):
        import numpy as np
        from tools.codex_assets.iford_temporal45 import views
        x = np.full(16000, 1800.)
        for k in (0,1,2):
            for weak in (False, True):
                rows = views(x, k, 14000, [5,16,25,39], np.random.default_rng(89),
                             np.zeros(27000), align_prefix=True, weak=weak)
                for i,(pcm,delay,speed,end) in enumerate(rows):
                    # Derive the boundary from emitted samples, not from label arithmetic.
                    expected = len(pcm)//2 - 14400 - len(np.arange(0,len(x),speed))
                    self.assertEqual(delay, expected)
                    self.assertAlmostEqual(end, expected+14000/speed)
                    if i:
                        self.assertTrue(27200 <= delay < 38400)

    def test_per_suite_budget(self):
        from tools.codex_assets.iford_select46 import dominates
        baseline = [54,56,12,3,2,0]
        self.assertTrue(dominates([55,56,12,3,2,0], baseline))
        for i in range(6):
            candidate = baseline.copy()
            candidate[i] += -1 if i<2 else 1
            self.assertFalse(dominates(candidate, baseline))
