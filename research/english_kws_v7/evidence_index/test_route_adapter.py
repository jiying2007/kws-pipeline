import unittest,torch
from route_adapter import RouteAdapter
class Tests(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(31);self.mean=torch.randn(1024);self.std=torch.rand(1024)+.1;self.x=torch.randn(4,1,1024)
 def test_zero_identity_both(self):
  for cross in (False,True):
   a=RouteAdapter(self.mean,self.std,cross);self.assertTrue(torch.equal(a(self.x),self.x))
 def test_bypass_bit_identical(self):
  a=RouteAdapter(self.mean,self.std,True)
  with torch.no_grad():a.fc2.weight.fill_(.2)
  z=a(self.x);self.assertTrue(torch.equal(z[...,512:],self.x[...,512:]));self.assertFalse(torch.equal(z[...,:512],self.x[...,:512]))
  self.assertTrue(bool(((z[...,:512]-self.x[...,:512]).abs()<=2*self.std[:512]+1e-6).all()))
 def test_cross_effect_isolated(self):
  for cross in (False,True):
   a=RouteAdapter(self.mean,self.std,cross)
   with torch.no_grad():a.fc2.weight.fill_(.1)
   y=self.x.clone();y[...,512:]+=3
   self.assertEqual(torch.equal(a(self.x)[...,:512],a(y)[...,:512]),not cross)
 def test_shape_guard(self):
  with self.assertRaises(ValueError):RouteAdapter(self.mean,self.std*0,True)
  with self.assertRaises(ValueError):RouteAdapter(self.mean,self.std,True)(self.x[..., :512])
if __name__=='__main__':unittest.main()
