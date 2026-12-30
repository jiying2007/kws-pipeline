import unittest,numpy as np
from highband import Protect,delay8
class T(unittest.TestCase):
 def test_parity(self):
  a=Protect();rng=np.random.default_rng(83);x=rng.integers(-12000,12000,1024,dtype=np.int16);y=rng.integers(-12000,12000,1024,dtype=np.int16);k=np.arange(-8,9);h=.4*np.sinc(.4*k)*np.hamming(17);h/=h.sum();ref=np.rint(delay8(x).astype(float)+np.convolve(y.astype(float)-x,h)[:len(x)]).clip(-32768,32767).astype(np.int16);np.testing.assert_array_equal(a.apply(x,y),ref);np.testing.assert_array_equal(a.apply(x,x),delay8(x))
  z=y.copy();z[512:]=0;np.testing.assert_array_equal(a.apply(x,y)[:512],a.apply(x,z)[:512])
 def test_contract(self):
  a=Protect()
  with self.assertRaises(ValueError):a.apply(np.zeros(10,np.int16),np.zeros(9,np.int16))
if __name__=='__main__':unittest.main()
