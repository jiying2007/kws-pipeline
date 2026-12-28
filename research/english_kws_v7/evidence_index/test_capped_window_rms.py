import unittest,numpy as np
from capped_window_rms import capped_window_rms
class CappedWindowRmsTests(unittest.TestCase):
 def test_bounds_and_quiet(self):
  x=np.array([[0,0],[1e-5,-1e-5],[.1,-.1],[1e-4,1e-4]],np.float32)
  y,r,g,v=capped_window_rms(x,.002)
  np.testing.assert_array_equal(v,[False,True,True,False]);self.assertTrue(np.all(g<=500.001));np.testing.assert_allclose(y[1],[.005,-.005],rtol=2e-7);np.testing.assert_allclose(y[2],[1,-1])
 def test_completed_independence(self):
  x=np.random.default_rng(2).normal(0,.02,(5,1920)).astype(np.float32)
  a=capped_window_rms(x,.002);b=capped_window_rms(x[:2],.002)
  for i in range(4):np.testing.assert_array_equal(a[i][:2],b[i])
  with self.assertRaises(ValueError):capped_window_rms(x,0)
if __name__=='__main__':unittest.main()
