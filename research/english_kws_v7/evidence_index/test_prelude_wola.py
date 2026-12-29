import unittest,numpy as np
from prelude_wola import *
class Test(unittest.TestCase):
 def test_unity(self):
  x=np.random.default_rng(1).normal(size=17001)
  y=enhance(x,mode='unity');np.testing.assert_allclose(y,x[:len(y)],atol=1e-12)
 def test_future(self):
  x=np.random.default_rng(2).normal(size=18000);cut=15982;b=x.copy();b[cut:]+=10
  a=enhance(x[:cut]);y=enhance(b)
  np.testing.assert_array_equal(a,y[:len(a)])
 def test_noise_only(self):
  x=np.random.default_rng(3).normal(size=32000);y=enhance(x);self.assertLess(np.mean(y[16000:]**2),np.mean(x[16000:len(y)]**2))
 def test_delay(self):
  for n in (16001,16000,16079,16320):
   c=available_sample(n);self.assertGreaterEqual(valid_length(c),n);self.assertLess(c-n,320);self.assertGreaterEqual(c-n,160)
 def test_invalid(self):
  with self.assertRaises(ValueError):enhance(np.zeros(320))
  with self.assertRaises(ValueError):enhance(np.zeros(16000),mode='bad')
if __name__=='__main__':unittest.main()
