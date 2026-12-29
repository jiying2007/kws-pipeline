import unittest
import numpy as np
from span_witness import span_ce
class SpanWitnessTests(unittest.TestCase):
    def test_gradient(self):
        z=np.array([[[.2,-.3],[.6,-.1]],[[.1,.2],[.4,.5]]]);a=[(0,0,0),(1,1,-1)]
        l,g=span_ce(z,a)
        for idx in [(0,0,0),(0,0,1),(1,1,0),(1,1,1),(0,1,0)]:
            x=z.copy();x[idx]+=1e-5;y=z.copy();y[idx]-=1e-5
            self.assertAlmostEqual(g[idx],(span_ce(x,a)[0]-span_ce(y,a)[0])/2e-5,places=7)
    def test_impossible_background(self):
        z=np.full((1,1,2),-np.inf);l,g=span_ce(z,[(0,0,-1)])
        self.assertEqual(l,0);np.testing.assert_array_equal(g,0)
        with self.assertRaises(ValueError):span_ce(z,[(0,0,0)])
    def test_anchor_duplicate(self):
        with self.assertRaises(ValueError):span_ce(np.zeros((1,1,2)),[(0,0,0),(0,0,-1)])
if __name__=='__main__':unittest.main()
