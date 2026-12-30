import unittest
import numpy as np
from geometry import delay
class TestDelay(unittest.TestCase):
 def test_integer(self):
  x=np.zeros(256);x[64]=1
  for d in (-32,-2,0,2,32):
   y=delay(x,d);self.assertEqual(np.argmax(y),64+d);self.assertAlmostEqual(y.sum(),1)
 def test_signed_phase_and_gain(self):
  n=np.arange(8192);f=.15;x=np.sin(2*np.pi*f*n)
  for d in (32,32.4,30.1,33.914,-1.914):
   y=delay(x,d)[128:-128];truth=np.sin(2*np.pi*f*(n-d))[128:-128]
   self.assertLess(np.sqrt(np.mean((y-truth)**2)),.002)
if __name__=='__main__':unittest.main()
