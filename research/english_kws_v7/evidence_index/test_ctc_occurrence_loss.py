import unittest,numpy as np
from ctc_occurrence_loss import occurrence_loss
from ctc_occurrence import occurrence_probability
class OccurrenceLossTests(unittest.TestCase):
 def test_grad_soft_and_hard(self):
  rng=np.random.default_rng(1139);x=rng.normal(size=(6,4));q=[(1,2),(1,1)]
  for y in (0.,1.,.37):
   a,g,p=occurrence_loss(x,q,y);self.assertAlmostEqual(p,occurrence_probability(x,q),places=12)
   for k in [(0,1),(3,0),(5,2)]:
    e=1e-6;x[k]+=e;u=occurrence_loss(x,q,y)[0];x[k]-=2*e;v=occurrence_loss(x,q,y)[0];x[k]+=e;self.assertAlmostEqual(g[k],(u-v)/(2*e),places=7)
   np.testing.assert_allclose(g.sum(1),0,atol=1e-10)
 def test_unreachable(self):
  x=np.zeros((2,3));self.assertIsNone(occurrence_loss(x,[(1,1)],1));a,g,p=occurrence_loss(x,[(1,1)],0);self.assertAlmostEqual(a,0);np.testing.assert_allclose(g,0,atol=1e-12)
 def test_overlap(self):
  x=np.zeros((5,3));q=[(1,2),(2,1),(1,2)];a,g,p=occurrence_loss(x,q,.5);self.assertAlmostEqual(p,occurrence_probability(x,q));self.assertTrue(np.isfinite(g).all())
if __name__=='__main__':unittest.main()
