import unittest,numpy as np
from positive_gradient_guard import protect_mixed_gradient
class GradientGuardTests(unittest.TestCase):
 def test_conflict(self):
  a=[np.array([2.,1.]),np.array([1.])]
  b=[np.array([-2.,-1.]),np.array([3.])]
  r,d=protect_mixed_gradient(a,b);self.assertTrue(d['projected']);self.assertAlmostEqual(d['dot_after'],0.,places=12)
 def test_no_conflict_or_zero(self):
  a=[np.array([1.,2.])];b=[np.array([2.,3.])]
  for x in (a,[np.zeros(2)]):
   z,d=protect_mixed_gradient(x,b);self.assertFalse(d['projected']);np.testing.assert_array_equal(z[0],b[0])
 def test_invalid(self):
  with self.assertRaises(ValueError):protect_mixed_gradient([np.array([1.])],[np.array([1.,2.])])
  with self.assertRaises(ValueError):protect_mixed_gradient([np.array([np.nan])],[np.array([1.])])
