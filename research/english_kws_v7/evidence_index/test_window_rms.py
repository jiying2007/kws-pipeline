import unittest,numpy as np
from window_rms import window_unit_rms
class WindowRmsTests(unittest.TestCase):
 def test_rms(self):
  a=np.array([[0,0,0],[.1,-.2,.3]],np.float32);b=window_unit_rms(a);np.testing.assert_array_equal(b[0],0);self.assertAlmostEqual(float(np.sqrt(np.mean(b[1]**2))),1,places=6)
 def test_independent(self):
  a=np.random.default_rng(4).normal(size=(5,1920));np.testing.assert_array_equal(window_unit_rms(a[:2]),window_unit_rms(a)[:2])
 def test_nonfinite(self):
  with self.assertRaises(ValueError):window_unit_rms([[np.inf]])
if __name__=='__main__':unittest.main()
