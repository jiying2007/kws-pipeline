import unittest,numpy as np
from position_margin_loss import position_margin_loss
class PositionMarginLossTest(unittest.TestCase):
 def test_gradient(self):
  x=np.random.default_rng(18).normal(size=(9,7))
  for label in (True,False):
   v,g,s=position_margin_loss(x,[1,4,3],label)
   for k in range(x.size):
    a=x.copy();b=x.copy();a.flat[k]+=1e-6;b.flat[k]-=1e-6
    d=(position_margin_loss(a,[1,4,3],label)[0]-position_margin_loss(b,[1,4,3],label)[0])/2e-6
    self.assertAlmostEqual(d,g.flat[k],places=6)
   np.testing.assert_allclose(g.sum(1),0,atol=1e-14)
 def test_invalid_repetition(self):
  self.assertIsNone(position_margin_loss(np.zeros((2,3)),[1,1],True))
 def test_open_negative(self):
  x=np.full((3,4),-4.);x[np.arange(3),[1,2,3]]=0
  l,g,s=position_margin_loss(x,[1,2,3],False)
  self.assertGreater(s,0);self.assertGreater(g[0,1],0)
