import unittest
import numpy as np
from representation_contract import stage0_length,expand_stage1,balanced_weights
class RepresentationContractTests(unittest.TestCase):
 def test_odd_trim(self):
  x=np.arange(35*256).reshape(35,256);y=expand_stage1(x,146)
  self.assertEqual(y.shape,(69,256));np.testing.assert_equal(y[0],y[1]);np.testing.assert_equal(y[-1],x[-1])
 def test_even(self):
  x=np.ones((34,256));self.assertEqual(expand_stage1(x,143).shape,(68,256))
 def test_reject(self):
  for x,k in [(np.ones((1,256)),146),(np.ones((35,255)),146),(np.full((35,256),np.nan),146),(np.ones((1,256)),8)]:
   with self.assertRaises(ValueError):expand_stage1(x,k)
 def test_balance(self):
  w=balanced_weights({1:4,2:16,39:1});self.assertAlmostEqual(sum(w[k]*n for k,n in {1:4,2:16,39:1}.items())/21,1.);self.assertAlmostEqual(w[1]/w[2],2)
 def test_bad(self):
  for v in ({},{0:2},{1:0},{40:1},{1:1.2}):
   with self.assertRaises(ValueError):balanced_weights(v)
if __name__=='__main__':unittest.main()
