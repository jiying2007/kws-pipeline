import importlib.util
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "numpy")), "research environment")
class Gate49(unittest.TestCase):
    def test_prefix_bounds(self):
        from tools.codex_assets.iford_align49 import prefix_length
        self.assertEqual(prefix_length([2, 10, 20, 30], 0, 1, 3), 3)
        self.assertEqual(prefix_length([2, 10, 20, 30], 4800, 1, 4), 3)
        self.assertEqual(prefix_length([2, 14, 20, 30], 0, 1, 3), 0)
        self.assertEqual(prefix_length([2, 10, 20, 30], 0, 1, 6), 0)
        with self.assertRaises(ValueError):
            prefix_length([2, 10, 10, 30], 0, 1, 3)

    def test_no_backdating_or_stale_support(self):
        import numpy as np
        from tools.codex_assets.iford_compare49 import conditional
        for t, expected in ((3, {}), (4, {10: 1}), (10, {10: 1}),
                            (16, {16: 1}), (17, {})):
            result = conditional([t], np.array([[.55,.2]]), [10], set(),
                                 {10: ([0,0],[.5,.1])}, .55, .5, False)
            self.assertEqual(result, (expected, 0))

    def test_veto_and_budget(self):
        import numpy as np
        from tools.codex_assets.iford_compare49 import conditional
        values = np.array([[.1, .7]])
        for scores in (([.1,0],[0,.8]), ([0,0],[.7,.7]), ([0,0],[.9,.8]), ([0,0],[0,.49])):
            self.assertEqual(conditional([4], values, [5], set(), {5:scores},
                                         .55,.50,False), ({},0))
        scores = {10: ([0,0],[.1,.9])}
        self.assertEqual(conditional([4],values,[],{7},scores,.55,.5,True), ({},0))
        self.assertEqual(conditional([4],values,[],set(),scores,.55,.5,True), ({10:2},1))
        self.assertEqual(conditional([4],values,[],set(),scores,.55,.5,False), ({},0))
