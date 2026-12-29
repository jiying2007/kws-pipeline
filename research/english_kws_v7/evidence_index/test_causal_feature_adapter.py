import unittest,torch
from causal_feature_adapter import CausalFeatureAdapter,masked_mse
class Test(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(2);self.x=torch.randn(3,12,416);self.m=CausalFeatureAdapter()
 def test_identity(self):
  torch.testing.assert_close(self.m(self.x),self.x,rtol=0,atol=0)
 def test_causal(self):
  with torch.no_grad():self.m.up.weight.normal_(0,.03)
  v=self.m(self.x);u=self.m(self.x[:,:5])
  torch.testing.assert_close(v[:,:5],u,rtol=1e-5,atol=1e-6);torch.testing.assert_close(v[:,:,256:],self.x[:,:,256:],rtol=0,atol=0)
 def test_clean_mask(self):
  a=self.x[:,:,:256];b=a.clone();b[:,3:]+=100;m=torch.zeros(a.shape[:2],dtype=torch.bool);m[:,:3]=True
  self.assertEqual(float(masked_mse(a,b,m)),0.)
 def test_geometry(self):
  with self.assertRaises(ValueError):self.m(self.x[:,:,:10])
 def test_gradient(self):
  self.m(self.x)[:,:,:256].square().mean().backward();self.assertGreater(float(self.m.up.weight.grad.abs().sum()),0)
if __name__=='__main__':unittest.main()
