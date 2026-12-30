import unittest
import numpy as np
from clock_core import matched_release
class Test(unittest.TestCase):
 def test_crop(self):
  a=np.arange(16400);z,c=matched_release(a,10000);self.assertEqual(c,20480);np.testing.assert_array_equal(z[:len(a)],a);self.assertTrue((z[len(a):]==0).all())
  a=np.arange(20800);z,c=matched_release(a,14400);self.assertEqual(c,20480);np.testing.assert_array_equal(z,a[:c])
 def test_short(self):
  with self.assertRaises(ValueError):matched_release(np.zeros(100),10000)
if __name__=='__main__':unittest.main()
