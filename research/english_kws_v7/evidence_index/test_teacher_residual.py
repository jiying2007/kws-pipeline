import unittest,torch
from teacher_residual import Residual
class Test(unittest.TestCase):
 def test_noop_and_param(self):
  z=torch.log_softmax(torch.randn(2,7,127),-1);x=torch.randn(2,7,1024)
  for kind,d in [('hidden',1024),('logit',127)]:
   m=Residual(kind,torch.zeros(d),torch.ones(d));torch.testing.assert_close(m(x,z),z,rtol=0,atol=2e-6)
   self.assertEqual(sum(w.numel()for w in m.parameters()),36832);m(x,z).square().mean().backward();self.assertGreater(float(m.up.weight.grad.abs().sum()),0)
 def test_nonfinite(self):
  with self.assertRaises(ValueError):Residual('hidden',torch.zeros(1024),torch.zeros(1024))
 def test_shape(self):
  m=Residual('logit',torch.zeros(127),torch.ones(127))
  with self.assertRaises(ValueError):m(torch.zeros(1,3,101),torch.zeros(1,3,127))
if __name__=='__main__':unittest.main()
