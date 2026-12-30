import unittest
import numpy as np
from replay_core import delay_pcm, blend_pcm
class Tests(unittest.TestCase):
 def test_delay(self):
  x=np.arange(8,dtype=np.int16);np.testing.assert_array_equal(delay_pcm(x,3),[0,0,0,0,1,2,3,4]);np.testing.assert_array_equal(delay_pcm(x,0),x)
  y=x.copy();y[5:]=100;np.testing.assert_array_equal(delay_pcm(x,3)[:8],delay_pcm(y,3)[:8])
 def test_blend(self):
  x=np.array([-32768,32767,3,-3],np.int16);np.testing.assert_array_equal(blend_pcm(x,x),x);np.testing.assert_array_equal(blend_pcm(x,-np.array([32767,32767,2,-2],np.int16)),[-32768,0,0,0])
 def test_bad(self):
  x=np.zeros(8,np.int16)
  for fn in (lambda:delay_pcm(x,8),lambda:blend_pcm(x,x[:4])):
   with self.assertRaises(ValueError):fn()
if __name__=='__main__':unittest.main()
