import unittest,importlib.util
HAS_TORCH=importlib.util.find_spec("torch") is not None
if HAS_TORCH:
 import torch
 from monotone_query_match import monotone_features,QueryMatcher
@unittest.skipUnless(HAS_TORCH,"optional torch research dependency")
class MonotoneQueryMatcherTests(unittest.TestCase):
 def test_order_and_gap(self):
  s=torch.full((2,10,2),-8.)
  s[0,1,0]=8;s[0,2,1]=8;s[1,2,0]=8;s[1,1,1]=8
  a=monotone_features(s,torch.tensor([10,10]),torch.tensor([2,2]),max_gap=3)
  self.assertGreater(a[0,0],a[1,0])
  s[0,2,1]=-8;s[0,9,1]=8
  a=monotone_features(s,torch.tensor([10,10]),torch.tensor([2,2]),max_gap=3)
  self.assertLess(a[0,0],7.)
 def test_pad_and_gradient(self):
  torch.manual_seed(1);m=QueryMatcher();x=torch.randn(2,18,672)
  q=torch.tensor([[4,5,0],[6,7,8]]);l=torch.tensor([2,3]);p=q[:,:1];b=q[:,1:];bl=l-1;lengths=torch.tensor([10,18])
  a=m(x,lengths,q,l,p,torch.ones(2,dtype=torch.long),b,bl)
  y=x.clone();y[0,10:]=2000;v=m(y,lengths,q,l,p,torch.ones(2,dtype=torch.long),b,bl)
  torch.testing.assert_close(a[0],v[0]);a.sum().backward();self.assertTrue(all(torch.isfinite(p.grad).all()for p in m.parameters()if p.grad is not None))
if __name__=='__main__':unittest.main()
