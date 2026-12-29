import unittest,torch
from learned_projection import Projection
class Test(unittest.TestCase):
 def test_zero_and_gradient(self):
  for d in (256,768):
   p=Projection(torch.randn(d,256),torch.randn(256),torch.rand(256)+.1)
   x=torch.randn(3,7,d);y=p(x);self.assertTrue(torch.equal(y,(x@p.proj-p.pm)/p.ps))
   y.square().mean().backward()
   self.assertGreater(float(p.up.weight.grad.abs().sum()),0)
   self.assertEqual(float(p.down.weight.grad.abs().sum()),0)
   self.assertEqual(sum(z.numel()for z in p.parameters()),32768)
 def test_shape_and_nonfinite(self):
  for d in (255,769):
   with self.assertRaises(ValueError):Projection(torch.zeros(d,256),torch.zeros(256),torch.ones(256))
  with self.assertRaises(ValueError):Projection(torch.zeros(768,256),torch.zeros(256),torch.zeros(256))
 def test_prefix_pointwise(self):
  p=Projection(torch.randn(768,256),torch.zeros(256),torch.ones(256))
  with torch.no_grad():p.up.weight.normal_()
  x=torch.randn(1,20,768)
  torch.testing.assert_close(p(x[:,:7]),p(x)[:,:7],rtol=1e-5,atol=1e-4)
if __name__=='__main__':unittest.main()
