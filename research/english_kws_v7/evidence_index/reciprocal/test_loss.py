import unittest
import torch
from loss import interaction,balanced,reciprocal
class Test(unittest.TestCase):
 def test_bias_cancel(self):
  x=torch.tensor([[[3.,1.],[0.,2.]]]);row=torch.tensor([[[8.],[4.]]]);col=torch.tensor([[[12.,-9.]]]);self.assertTrue(torch.equal(interaction(x),interaction(x+row+col)))
 def test_reciprocal(self):
  good=torch.tensor([[[3.,-3.],[-3.,3.]]]);bad=torch.tensor([[[3.,-3.],[3.,-3.]]]);self.assertLess(float(reciprocal(good)),float(reciprocal(bad)));self.assertLess(float(balanced(good)),float(balanced(bad)))
 def test_gradient(self):
  z=torch.randn(8,2,2,requires_grad=True);(balanced(z)+reciprocal(z)).backward();self.assertTrue(torch.isfinite(z.grad).all())
if __name__=='__main__':unittest.main()
