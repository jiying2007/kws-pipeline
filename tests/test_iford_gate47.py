import importlib.util
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("numpy","torch")), "research environment")
class Gate47(unittest.TestCase):
    def test_both_directions_same_word(self):
        import numpy as np
        from tools.codex_assets.iford_eval47 import adjacent
        seq = np.array([[.81,0],[0,.64],[0,0]])
        word = np.array([[0,1.],[1.,0],[0,0]])
        np.testing.assert_allclose(adjacent(seq,word),[[0,0],[.9,.8],[0,0]])

    def test_expiry_and_first_chunk(self):
        import numpy as np
        from tools.codex_assets.iford_eval47 import adjacent
        seq = np.array([[1.,0],[0,0],[0,0]])
        word = np.array([[1.,0],[0,0],[1.,0]])
        self.assertFalse(adjacent(seq,word).any())
        with self.assertRaises(ValueError):
            adjacent(seq,word[:1])
