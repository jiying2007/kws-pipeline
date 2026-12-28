import unittest
import numpy as np
from reduced_rank_regression import reduced_rank
class ReducedRankRegressionTests(unittest.TestCase):
 def test_exact(self):
  r=np.random.default_rng(3);x=r.normal(size=(500,16));w=r.normal(size=(16,3))@r.normal(size=(3,12));b=r.normal(size=12);y=x@w+b
  a,c,d=reduced_rank(x,y,3,1e-8);np.testing.assert_allclose(x@a@c+d,y,atol=3e-6)
 def test_offsets(self):
  x=np.ones((10,3));y=np.tile([4.,6.],(10,1));a,b,c=reduced_rank(x,y,1);np.testing.assert_allclose(x@a@b+c,y)
 def test_reject(self):
  with self.assertRaises(ValueError):reduced_rank(np.ones((2,3)),np.ones((3,3)),1)
if __name__=='__main__':unittest.main()
