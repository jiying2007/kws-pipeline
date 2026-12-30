import unittest
import numpy as np
from prefix_core import previous_centers,subtract_prefix
class Test(unittest.TestCase):
 def test_before(self):
  z=previous_centers(10000,3200,6300,5700)
  self.assertTrue((z-200>=3200).all());self.assertTrue((z+200<=5500).all())
  with self.assertRaises(ValueError):previous_centers(10000,3200,3400,3300)
 def test_subtract(self):
  x=np.arange(24).reshape(2,3,4);r=np.ones((2,4));y=subtract_prefix(x,r,True)
  np.testing.assert_array_equal(y[...,-1],x[...,-1]);np.testing.assert_array_equal(y[...,:-1],x[...,:-1]-1)
  np.testing.assert_array_equal(subtract_prefix(x,r),x-1)
  with self.assertRaises(ValueError):subtract_prefix(x,r[:1])
if __name__=='__main__':unittest.main()
