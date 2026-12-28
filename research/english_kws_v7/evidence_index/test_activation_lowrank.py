import unittest
import numpy as np
from activation_lowrank import factor,mac_count
class ActivationLowrankTests(unittest.TestCase):
 def test_full(self):
  r=np.random.default_rng(7);w=r.normal(size=(8,5));x=r.normal(size=(37,8));y=x@w
  for args in [(),(y.mean(0),np.cov(y,rowvar=False))]:
   a,b,c=factor(w,5,*args);np.testing.assert_allclose(x@a@b+c,y,atol=2e-6)
 def test_output_aware(self):
  w=np.diag([9.,2.,1.]);x=np.array([[0.,10.,0.],[0.,-10.,0.],[0.,0.,1.]]);y=x@w
  a,b,c=factor(w,1);e=np.linalg.norm(x@a@b+c-y)
  a,b,c=factor(w,1,y.mean(0),np.cov(y,rowvar=False));self.assertLess(np.linalg.norm(x@a@b+c-y),e)
 def test_budget(self):
  self.assertEqual(mac_count(288,128,8,950),3161600)
  with self.assertRaises(ValueError):factor(np.eye(2),3)
if __name__=='__main__':unittest.main()
