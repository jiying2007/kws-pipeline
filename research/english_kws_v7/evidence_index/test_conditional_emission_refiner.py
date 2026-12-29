import unittest,importlib.util
HAS_TORCH=importlib.util.find_spec('torch')is not None
if HAS_TORCH:
 import torch
 from conditional_emission_refiner import ConditionalEmissionRefiner,reverse_valid
@unittest.skipUnless(HAS_TORCH,'optional torch research dependency')
class ConditionalRefinerTests(unittest.TestCase):
 def test_equal_size_identity(self):
  x=torch.randn(2,7,5);p=torch.randn(2,7,127).log_softmax(-1);n=torch.tensor([7,4]);a=ConditionalEmissionRefiner(5,8,False);b=ConditionalEmissionRefiner(5,8,True)
  self.assertEqual(sum(q.numel()for q in a.parameters()),sum(q.numel()for q in b.parameters()))
  torch.testing.assert_close(a(x,p,n),p,atol=2e-6,rtol=1e-6);torch.testing.assert_close(b(x,p,n),p,atol=2e-6,rtol=1e-6)
 def test_visible_padding_no_future(self):
  torch.manual_seed(1);x=torch.randn(2,9,5);n=torch.tensor([5,9]);p=torch.randn(2,9,127).log_softmax(-1)
  for flag in (False,True):
   m=ConditionalEmissionRefiner(5,8,flag)
   with torch.no_grad():m.out.weight.normal_();m.out.bias.normal_()
   y=m(x,p,n);z=x.clone();z[0,5:]=100
   torch.testing.assert_close(y[0,:5],m(z,p,n)[0,:5],atol=1e-6,rtol=1e-6)
   torch.testing.assert_close(y[0,:5],m(x[0:1,:5],p[0:1,:5],n[:1])[0],atol=1e-6,rtol=1e-6)
 def test_reverse_contract(self):
  x=torch.arange(12).reshape(2,6,1);n=torch.tensor([3,5]);torch.testing.assert_close(reverse_valid(reverse_valid(x,n),n),x)
  with self.assertRaises(ValueError):reverse_valid(x,torch.tensor([7,5]))
if __name__=='__main__':unittest.main()
