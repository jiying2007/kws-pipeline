import unittest
import numpy as np
from causal_wiener import enhance,H
class Tests(unittest.TestCase):
 def test_bypass(self):
  rng=np.random.default_rng(3);x=rng.integers(-30000,30000,8199,dtype=np.int16);y=enhance(x,'bypass');self.assertEqual(len(y),(len(x)-H)//H*H);np.testing.assert_array_equal(np.rint(y).astype(np.int16),x[:len(y)])
 def test_causality(self):
  rng=np.random.default_rng(7);x=rng.normal(size=16000);n=8000;y=enhance(x);z=enhance(x[:n+H]);self.assertEqual(len(z),n);np.testing.assert_array_equal(y[:n],z)
  x[n+H:]=rng.normal(size=len(x)-n-H)*999;np.testing.assert_array_equal(enhance(x)[:n],z)
 def test_zero(self):
  z=enhance(np.zeros(1600));np.testing.assert_array_equal(z,np.zeros(len(z)))
 def test_input(self):
  with self.assertRaises(ValueError):enhance([1,2,3],noise=[1,2,3])
  with self.assertRaises(ValueError):enhance([1,2,3],'oracle_psd',[1,2])
 def test_boundaries_and_oracle(self):
  rng=np.random.default_rng(9);x=rng.integers(-32768,32768,3210,dtype=np.int16);x[0]=-32768
  for n in (159,160,161,319,320,321,479,480,481,3210):
   z=enhance(x[:n],'bypass');self.assertEqual(len(z),max(0,(n-160)//160*160));np.testing.assert_array_equal(np.rint(z).astype(np.int16),x[:len(z)])
  n=1600;noise=rng.normal(size=len(x));ref=enhance(x,'oracle_psd',noise)
  for end in (320,480,960,1600,1760):
   y=enhance(x[:end+160],'oracle_psd',noise[:end+160]);np.testing.assert_array_equal(y,ref[:end])
  noise[n+160:]*=999;np.testing.assert_array_equal(enhance(x,'oracle_psd',noise)[:n],ref[:n])
if __name__=='__main__':unittest.main()
