import unittest,numpy as np
from occurrence_pair_margin import pair_event_margin
from numpy_native_trainability import logsoftmax
class PairMarginTests(unittest.TestCase):
 def test_gradient(self):
  rng=np.random.default_rng(7);a=rng.normal(size=(4,3));b=rng.normal(size=(4,3));l,g,h,_=pair_event_margin(logsoftmax(a),logsoftmax(b),[1,2])
  for x,gg,idx in [(a,g,0),(b,h,1)]:
   for t,k in np.ndindex(x.shape):
    x0=x[t,k];x[t,k]=x0+1e-5;u=pair_event_margin(logsoftmax(a),logsoftmax(b),[1,2])[0];x[t,k]=x0-1e-5;v=pair_event_margin(logsoftmax(a),logsoftmax(b),[1,2])[0];x[t,k]=x0;self.assertAlmostEqual((u-v)/2e-5,gg[t,k],places=6)
 def test_mass_not_closed_set(self):
  a=logsoftmax(np.zeros((5,3)));_,g,h,d=pair_event_margin(a,a,[1,2]);self.assertTrue(d['relative_active']);np.testing.assert_allclose(g.sum(1),0,atol=1e-12);np.testing.assert_allclose(h.sum(1),0,atol=1e-12)
 def test_bad(self):
  a=logsoftmax(np.zeros((4,3)))
  with self.assertRaises(ValueError):pair_event_margin(a,a,[1],negative_cap=0)
if __name__=='__main__':unittest.main()
