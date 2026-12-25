import unittest
import numpy as np
from source_pair_balance import *
class Tests(unittest.TestCase):
 def test_margins(self):
  x=np.array([[4.,2.,1.,1.],[1.,2.,4.,2.]])
  y=balance_pair_weights(x)
  np.testing.assert_allclose(y.sum(0),2,atol=1e-10,rtol=0);np.testing.assert_allclose(y.sum(1),4,atol=1e-10,rtol=0)
  self.assertGreater(y[0,0],y[1,0]);self.assertLess(y[0,2],y[1,2])
 def test_invariant(self):
  x=np.array([[1.,2.,4.],[3.,6.,12.]])
  np.testing.assert_allclose(balance_pair_weights(x),1.,atol=1e-10)
  np.testing.assert_allclose(balance_pair_weights(x*10),balance_pair_weights(x),atol=1e-10)
 def test_reciprocal(self):
  x=np.array([[4.,1.,2.],[1.,4.,1.]])
  a=balance_pair_weights(x);b=balance_pair_weights(1/x)
  np.testing.assert_allclose(a+b,2,atol=1e-10)
 def test_invalid(self):
  for x in ([1,2],[[1,0]],[[float('nan')]],[[1,-1]]):
   with self.assertRaises(ValueError):balance_pair_weights(x)
if __name__=='__main__':unittest.main()
