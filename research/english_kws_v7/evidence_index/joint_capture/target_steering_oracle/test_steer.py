import unittest,numpy as np
from steer import apply,delay,tdoa,filter_coef
class T(unittest.TestCase):
 def test_zero(self):
  x=np.arange(200,dtype=np.int16);a=np.stack([x,x],1);np.testing.assert_array_equal(apply(a,0),delay(x))
 def test_tie(self):
  a=np.array([[1,0],[3,0],[-1,0],[-3,0]]+[[0,0]]*40,dtype=np.int16);np.testing.assert_array_equal(apply(a,0)[32:36],[0,2,0,-2])
 def test_causal(self):
  a=np.random.default_rng(1).integers(-10000,10000,(200,2),dtype=np.int16);b=a.copy();b[100:]=0
  np.testing.assert_array_equal(apply(a,tdoa(60))[:100],apply(b,tdoa(60))[:100])
 def test_phase(self):
  d=tdoa(60);h=filter_coef(d);w=2*np.pi*1000/16000;self.assertLess(abs(np.exp(-1j*w*np.arange(65))@h-np.exp(-1j*w*(32-d))),.005)
if __name__=='__main__':unittest.main()
