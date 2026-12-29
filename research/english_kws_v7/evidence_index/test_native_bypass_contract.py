import unittest
import numpy as np
from native_bypass_contract import repeat_to_grid,combine_visible
class NativeBypassTests(unittest.TestCase):
 def test_grid_remainders(self):
  a=np.arange(12,dtype=np.float32).reshape(3,1,4)
  for f in (2,4):
   for n in range(2*f+1,3*f+1):
    np.testing.assert_array_equal(repeat_to_grid(a,f,n),np.stack([a[i//f]for i in range(n)]))
 def test_reject_invalid(self):
  a=np.zeros((2,1,3),np.float32)
  for f,n in ((0,3),(2,5),(2,2),(2,0)):
   with self.assertRaises(ValueError):repeat_to_grid(a,f,n)
  for w in (np.array([-1,0,1]),np.array([0,1,2]),np.array([0,1,np.nan]),np.zeros(4)):
   with self.assertRaises(ValueError):combine_visible(a,a,w)
 def test_channel_bypass_and_phase(self):
  a=np.array([[[1.,2.,3.]],[[3.,4.,5.]]],np.float32);b=np.repeat(np.array([[[5.,8.,9.]]],np.float32),2,axis=0);w=np.array([0.,.5,1.],np.float32)
  c=combine_visible(a,b,w)
  np.testing.assert_array_equal(c,np.array([[[1,5,9]],[[3,6,9]]],np.float32))
  self.assertFalse(np.array_equal(c[0],c[1]))
if __name__=='__main__':unittest.main()
