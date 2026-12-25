import unittest
import numpy as np
from context_intervention import *
class Tests(unittest.TestCase):
 def test_exact(self):
  x=np.arange(24,dtype=np.float32).reshape(1,4,6);y=x+100
  a,b=swap_context(x,y,[1,3])
  np.testing.assert_array_equal(a[:,:,[1,3]],y[:,:,[1,3]])
  np.testing.assert_array_equal(a[:,:,[0,2,4,5]],x[:,:,[0,2,4,5]])
  np.testing.assert_array_equal(b[:,:,[1,3]],x[:,:,[1,3]])
  np.testing.assert_array_equal(b[:,:,[0,2,4,5]],y[:,:,[0,2,4,5]])
  np.testing.assert_array_equal(y,x+100)
 def test_reverse(self):
  x=np.zeros((1,2,4));y=x+1
  a,b=swap_context(x,y,[0]);c,d=swap_context(y,x,[0])
  np.testing.assert_array_equal(a,d);np.testing.assert_array_equal(b,c)
 def test_mass(self):
  x=np.zeros((1,2,4));y=x+1
  self.assertEqual(energy_partition(x,y,[0]),dict(total=8.,selected=2.,complement=6.,fraction=.25))
  self.assertIsNone(energy_partition(x,x,[0])['fraction'])
 def test_invalid(self):
  x=np.zeros((1,4,4))
  for i in ([],[-1],[4],[0,0],[0,1,2,3]):
   with self.assertRaises(ValueError):swap_context(x,x,i)
  with self.assertRaises(ValueError):swap_context(x,x.astype('float32'),[1])
 def test_dose(self):
  x=np.zeros((1,2,4),dtype=np.float32);y=x+2
  z,a,d=match_encoder_dose(x,y,[1,2],1.)
  self.assertEqual(a,.25);self.assertAlmostEqual(d,1.);np.testing.assert_array_equal(z[:,:,[0,3]],x[:,:,[0,3]])
  with self.assertRaises(ValueError):match_encoder_dose(x,y,[1],100.)
 def test_factorial(self):
  a,r=signed_factorial(-.8,-.3,-.3,.2)
  self.assertAlmostEqual(a,.2);self.assertAlmostEqual(r,0.)
  self.assertAlmostEqual(signed_factorial(-.8,-.3,-.3,.4)[1],.2)
  with self.assertRaises(ValueError):signed_factorial(0,0,0,float('nan'))
if __name__=='__main__':unittest.main()
