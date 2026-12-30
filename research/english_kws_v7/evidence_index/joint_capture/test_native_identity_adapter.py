import unittest,torch
from adapter import NativeAdapter
class Test(unittest.TestCase):
 def test_zero_init(self):
  torch.manual_seed(1);m=NativeAdapter(12,5,3,4);h=torch.randn(2,7,12);z=torch.randn(2,7,5);b=z.log_softmax(-1)
  for identity in (True,False):torch.testing.assert_close(m(h,z,identity),b,atol=3e-7,rtol=1e-6)
 def test_gate_and_derivative(self):
  torch.manual_seed(2);m=NativeAdapter(12,5,3,4);m.v.weight.data.normal_();h=torch.randn(3,9,12);z=torch.randn(3,9,5);base=z.log_softmax(-1);p=m(h,z,True);q=m(h,z,False)
  torch.testing.assert_close(p[...,3],base[...,3],atol=5e-7,rtol=1e-6)
  torch.testing.assert_close(p.exp().sum(-1),torch.ones_like(p[...,3]),atol=1e-6,rtol=1e-6)
  self.assertGreater(float((q[...,3]-base[...,3]).abs().max()),1e-4)
  torch.testing.assert_close(torch.cat((p[...,:3],p[...,4:]),-1).softmax(-1),torch.cat((q[...,:3],q[...,4:]),-1).softmax(-1))
  p[...,0].mean().backward();self.assertTrue(torch.isfinite(m.v.weight.grad).all())
 def test_extreme_gate(self):
  m=NativeAdapter(2,3,1,1);z=torch.tensor([[-100.,100.,-101.]]);p=m(torch.ones(1,2),z,True);self.assertTrue(torch.isfinite(p).all());torch.testing.assert_close(p[...,1],z.log_softmax(-1)[...,1])
if __name__=='__main__':unittest.main()
