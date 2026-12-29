import unittest
try:import torch
except ImportError:torch=None
if torch is not None:
 from ctc_position_pool import pool_position_logits,matched_js
 from ctc_identity_residual import reference_posterior
 import numpy as np
@unittest.skipIf(torch is None,'torch required')
class PositionPoolTest(unittest.TestCase):
 def test_state_repeats(self):
  x=np.log(np.array([[.4,.4,.2],[.5,.3,.2],[.3,.5,.2]]));_,m,s=reference_posterior(x,[1,1],return_states=True)
  self.assertEqual(s.shape,(3,5));np.testing.assert_allclose(s[:,1]+s[:,3],m[:,1]);self.assertEqual(s[0,1],1);self.assertEqual(s[2,3],1)
 def test_pool_mask(self):
  x=torch.arange(12.).reshape(2,3,2);w=torch.zeros(2,3,2);w[:,0,0]=.5;w[:,1,0]=.5
  p,a=pool_position_logits(x,w);self.assertTrue(torch.allclose(p[:,0],x[:,:2].mean(1)));self.assertFalse(a[:,1].any())
 def test_match(self):
  x=torch.randn(2,2,4,dtype=torch.double);x=x[:,None].expand(-1,3,-1,-1).reshape(6,2,4).clone().requires_grad_();a=torch.ones(6,2,dtype=torch.bool)
  self.assertAlmostEqual(float(matched_js(x,a)),0.,places=12)
  y=x.clone();y[0,0,0]+=3
  z=matched_js(y,a);self.assertGreater(float(z),0);z.backward();self.assertTrue(torch.isfinite(x.grad).all())
  a[0,1]=False
  with self.assertRaises(ValueError):matched_js(x,a)
if __name__=='__main__':unittest.main()
