import unittest
import numpy as np
from energy import basis,decompose,slot_snr
class T(unittest.TestCase):
 def test_ortho(self):
  b=basis();self.assertTrue(np.allclose(b.T@b,np.eye(40)));self.assertTrue(np.allclose(b[:,-1],np.ones(40)/np.sqrt(40)))
 def test_shift(self):
  x=np.arange(40);a=decompose(x);b=decompose(x+2);self.assertTrue(np.allclose(a[:-1],b[:-1]));self.assertAlmostEqual(b[-1]-a[-1],2*np.sqrt(40))
 def test_snr(self):
  self.assertAlmostEqual(slot_snr(np.ones(5),np.ones(5)*.1,1,4),20)
  self.assertIsNone(slot_snr(np.ones(5),np.zeros(5),0,5))
  with self.assertRaises(ValueError):slot_snr(np.ones(5),np.ones(3),0,3)
if __name__=='__main__':unittest.main()
