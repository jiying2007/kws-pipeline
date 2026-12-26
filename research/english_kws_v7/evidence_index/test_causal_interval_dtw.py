import unittest
import numpy as np
from enrollment_template_dtw import full_dtw
from causal_interval_dtw import interval_dtw
class CausalIntervalDtwTest(unittest.TestCase):
 def test_every_interval(self):
  for L in (1,3,7):
   x=np.random.default_rng(L).random((10,L));y=interval_dtw(x,5)
   for t in range(10):
    for a in range(min(5,t+1)):self.assertAlmostEqual(y[t,a],full_dtw(x[t-a:t+1])[0],places=12)
   self.assertTrue(np.isinf(y[np.arange(5)[None,:]>np.arange(10)[:,None]]).all())
 def test_prefix(self):
  x=np.random.default_rng(3).random((13,5));np.testing.assert_array_equal(interval_dtw(x,8)[:8],interval_dtw(x[:8],8))
 def test_bad(self):
  with self.assertRaises(ValueError):interval_dtw([[float('nan')]],2)
