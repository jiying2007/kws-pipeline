import unittest,numpy as np
from sequence_coverage import coverage_loss
class SequenceCoverageTests(unittest.TestCase):
 def test_grad(self):
  x=np.random.default_rng(1).normal(size=(7,5));q=[1,2,2,3];a,g,n=coverage_loss(x,q)
  for k in ((0,0),(3,1),(6,4)):
   d=1e-6;x[k]+=d;u=coverage_loss(x,q)[0];x[k]-=2*d;v=coverage_loss(x,q)[0];x[k]+=d;self.assertAlmostEqual(g[k],(u-v)/(2*d),places=7)
 def test_blank_collapse(self):
  x=np.zeros((10,4));x[:,0]=10;_,g,n=coverage_loss(x,[1,2,3]);self.assertLess(n,.01);self.assertGreater(g[:,0].sum(),0);self.assertLess(g[:,1:].sum(),0)
 def test_invalid(self):
  with self.assertRaises(ValueError):coverage_loss(np.zeros((2,3)),[1,1,2])
if __name__=='__main__':unittest.main()
