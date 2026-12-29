import unittest,numpy as np
from rnnoise_causal import *
class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.r=RNNoise()
 def test_available(self):
  for cut in (1600,1601,16079,18003):
   a=availability(cut);self.assertGreaterEqual(a-cut,340);self.assertLess(a-cut,500);self.assertGreaterEqual(a-340,cut)
 def test_prefix(self):
  r=np.random.default_rng(7);x=r.normal(0,1800,10003);cut=8001
  for neural in (False,True):
   a=self.r.process(x[:cut],neural);b=self.r.process(x,neural);np.testing.assert_array_equal(a,b[:len(a)])
 def test_delay_bypass(self):
  x=np.zeros(8000);x[2048]=10000;y=self.r.process(x,False);self.assertEqual(int(np.argmax(abs(y))),2048)
 def test_finite_reset(self):
  x=np.random.default_rng(9).normal(0,1200,9000);a=self.r.process(x);b=self.r.process(x);np.testing.assert_array_equal(a,b);self.assertTrue(np.isfinite(a).all())
 def test_invalid(self):
  with self.assertRaises(ValueError):self.r.process(np.zeros(100))
if __name__=='__main__':unittest.main()
