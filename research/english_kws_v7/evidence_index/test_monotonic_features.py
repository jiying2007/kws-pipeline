import itertools,unittest,math
import numpy as np
from monotonic_features import monotonic_mass
class MonotonicTests(unittest.TestCase):
    def test_exhaustive(self):
        rng=np.random.default_rng(176)
        for T in range(1,5):
            for opt in [(False,False),(True,False,True),(False,True,False),(True,True,False,True)]:
                x=rng.normal(size=(T,len(opt)))
                paths=[z for z in itertools.product(range(len(opt)),repeat=T) if tuple(sorted(z))==z and all(i in z for i,b in enumerate(opt) if not b)]
                a=sum(math.exp(sum(x[t,j] for t,j in enumerate(z))) for z in paths)
                self.assertAlmostEqual(math.exp(monotonic_mass(x,opt)),a,places=10)
    def test_impossible(self):
        self.assertTrue(np.isneginf(monotonic_mass(np.zeros((2,3)),(False,False,False))))
        self.assertEqual(monotonic_mass(np.zeros((1,3)),(True,False,True)),0)
    def test_invalid(self):
        for x,o in [(np.ones((2,2)),(True,True)),(np.ones((2,2)),(False,)),(np.array([[np.nan]]),(False,))]:
            with self.assertRaises(ValueError):monotonic_mass(x,o)
