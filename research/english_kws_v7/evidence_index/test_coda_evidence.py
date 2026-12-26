import unittest,numpy as np
from coda_evidence import causal_features,bag_score_gradient,bag_loss_gradient,delayed_local_gate
class TestCodaEvidence(unittest.TestCase):
 def test_causal_prefix(self):
  a=np.random.default_rng(1).normal(size=(20,80));b=a.copy();b[12:]+=3
  np.testing.assert_array_equal(causal_features(a)[:12],causal_features(b)[:12])
  np.testing.assert_array_equal(causal_features(a,40)[:3],causal_features(b,40)[:3])
 def test_bag_gradient(self):
  rng=np.random.default_rng(3);x=rng.normal(size=(6,5));w=rng.normal(size=5);d=rng.normal(size=5);b=.2
  l,g,h=bag_loss_gradient(x,w,b,1)
  a=bag_loss_gradient(x,w+1e-5*d,b+1e-5,1)[0];c=bag_loss_gradient(x,w-1e-5*d,b-1e-5,1)[0]
  self.assertAlmostEqual((a-c)/2e-5,float(g@d+h),places=8)
  self.assertAlmostEqual(bag_score_gradient(np.repeat(x,2,axis=0),w,b)[0],bag_score_gradient(x,w,b)[0])
 def test_delay_no_future(self):
  t=np.arange(1,8)*160;v=np.array([-3,-3,-3,1,3,-3,-3],float)
  a=delayed_local_gate(640,t,v,160,160,True);self.assertEqual(a['emission'],800);self.assertTrue(a['accept'])
  q=v.copy();q[5:]+=100;self.assertEqual(a,delayed_local_gate(640,t,q,160,160,True))
  self.assertIsNone(delayed_local_gate(1120,t,v,160,160,True))
