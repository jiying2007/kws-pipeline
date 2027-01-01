import unittest
import numpy as np,torch
from distill import clock_indices,point,relation
class Test(unittest.TestCase):
 def test_clock(self):
  i,v=clock_indices(100,200,32000);c=200+320*np.arange(100);r=(i+1)*160
  self.assertTrue(np.all((r-c)==760));self.assertTrue(np.all(r[v]>=c[v]+200));self.assertTrue(np.all(c[v]>=3200));self.assertTrue(np.all(c[v]<28800));self.assertTrue(np.all(np.diff(i)==2))
 def test_relation_invariance(self):
  rng=torch.Generator().manual_seed(1);t=torch.nn.functional.normalize(torch.randn(2,20,8,generator=rng),dim=-1);Q=torch.linalg.qr(torch.randn(8,8,generator=rng)).Q;v=torch.ones(2,20,dtype=torch.bool);h=(t@Q).requires_grad_()
  self.assertLess(float(relation(h,t,v)),1e-10);self.assertGreater(float(point(h,t,v)),.1);relation(h,t,v).backward();self.assertTrue(torch.isfinite(h.grad).all())
 def test_mask(self):
  t=torch.nn.functional.normalize(torch.randn(1,20,4),dim=-1);v=torch.zeros(1,20,dtype=torch.bool);v[:,2:12]=True;h=t.clone();h[:,12:]=10*torch.randn_like(h[:,12:]);self.assertLess(abs(float(point(h,t,v))),1e-6);self.assertLess(float(relation(h,t,v)),1e-10)
if __name__=='__main__':unittest.main()
