import unittest,importlib.util
HAS_TORCH=importlib.util.find_spec('torch') is not None
if HAS_TORCH:
 import torch
 from recent_query_match import recent_features,RecentQueryMatcher
@unittest.skipUnless(HAS_TORCH,'optional torch research dependency')
class RecentQueryMatcherTests(unittest.TestCase):
 def test_late_and_early(self):
  x=torch.full((2,36,2),-8.);x[0,1,0]=8.;x[0,2,1]=8.;x[1,32,0]=8.;x[1,33,1]=8.
  a=recent_features(x,torch.tensor([36,36]),torch.tensor([2,2]),last_frames=8)
  self.assertAlmostEqual(float(a[0,1]),8.);self.assertAlmostEqual(float(a[1,1]),8.);self.assertLess(float(a[0,0]),float(a[1,0]))
 def test_padding_and_grad(self):
  torch.manual_seed(1);m=RecentQueryMatcher(last_frames=6);x=torch.randn(2,22,672);q=torch.tensor([[4,5],[6,7]]);l=torch.tensor([2,2]);lengths=torch.tensor([10,22]);one=torch.ones(2,dtype=torch.long)
  a=m(x,lengths,q,l,q[:,:1],one,q[:,1:],one);p=x.clone();p[0,10:]=1000;v=m(p,lengths,q,l,q[:,:1],one,q[:,1:],one);torch.testing.assert_close(a[0],v[0]);a.sum().backward();self.assertTrue(all(torch.isfinite(p.grad).all()for p in m.parameters()if p.grad is not None))
if __name__=='__main__':unittest.main()
