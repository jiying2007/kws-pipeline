import unittest,torch
from paired_crosscorr import diagonal_crosscorr
class Test(unittest.TestCase):
 def setUp(self):
  self.x=torch.randn(6,5,3,generator=torch.Generator().manual_seed(3));self.m=torch.ones(6,5,dtype=torch.bool);self.m[-2:,3:]=False
 def test_same_affine(self):
  self.assertLess(float(diagonal_crosscorr(self.x,self.x*2+7,self.m)),1e-7)
 def test_anticorr(self):
  self.assertGreater(float(diagonal_crosscorr(self.x,-self.x,self.m)),3.9)
 def test_hidden_padding(self):
  a=self.x.clone();b=self.x.clone();a[~self.m]=float('nan');b[~self.m]=100000
  torch.testing.assert_close(diagonal_crosscorr(a,b,self.m),diagonal_crosscorr(self.x,self.x,self.m))
 def test_no_active_variance(self):
  a=torch.ones_like(self.x,requires_grad=True);v=diagonal_crosscorr(a,a.detach(),self.m);self.assertEqual(float(v),0.);v.backward();self.assertTrue(torch.isfinite(a.grad).all())
 def test_bad(self):
  with self.assertRaises(ValueError):diagonal_crosscorr(self.x,self.x[:3],self.m)
if __name__=='__main__':unittest.main()
