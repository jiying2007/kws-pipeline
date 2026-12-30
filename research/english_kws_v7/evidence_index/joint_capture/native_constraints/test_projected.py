import unittest,torch
from projected import project_two
from full_adapter import FullAdapter
class Test(unittest.TestCase):
 def test_orthogonal(self):
  d=torch.tensor([2.,3.,4.]);a=torch.tensor([1.,0.,0.]);b=torch.tensor([0.,1.,0.]);torch.testing.assert_close(project_two(d,a,b),torch.tensor([0.,0.,4.]))
 def test_one_or_degenerate(self):
  d=torch.tensor([1.,2.]);a=torch.tensor([1.,0.]);zero=torch.zeros_like(a);torch.testing.assert_close(project_two(d,a,zero),torch.tensor([0.,2.]));torch.testing.assert_close(project_two(d,a,-a),torch.tensor([0.,2.]));torch.testing.assert_close(project_two(-d,a,a),-d)
 def test_random(self):
  torch.manual_seed(10)
  for _ in range(100):
   a,b,d=torch.randn(3,7,dtype=torch.float64);x=project_two(d,a,b);self.assertLessEqual(float(a@x),1e-8);self.assertLessEqual(float(b@x),1e-8);self.assertLessEqual(float((x-d).norm()),float(d.norm())+1e-8)
 def test_gate(self):
  m=FullAdapter(5,6,3);h=torch.randn(2,4,5);z=torch.randn(2,4,6);m.w.weight.data.normal_();p=m(h,z);torch.testing.assert_close(p[...,3],z.log_softmax(-1)[...,3],atol=1e-6,rtol=1e-6);torch.testing.assert_close(p.exp().sum(-1),torch.ones_like(p[...,3]))
if __name__=='__main__':unittest.main()
