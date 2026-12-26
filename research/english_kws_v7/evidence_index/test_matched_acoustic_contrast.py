import sys,unittest
import numpy as np
from matched_acoustic_contrast import *
class Test(unittest.TestCase):
 def test_effect(self):
  a=np.zeros((4,3));b=a+2
  e,n=contrast(a,b,a+1,b+1)
  np.testing.assert_allclose(e,4);np.testing.assert_allclose(n,1)
 def test_reversal(self):
  a=np.zeros((4,3));b=a+2
  e,n=contrast(a,b,b,a);np.testing.assert_allclose(e,-4);np.testing.assert_allclose(n,4)
 def test_region(self):
  d=region_score(np.arange(4),[1,2,3,4],[0]*4,[1,0,1,1],0,3)
  self.assertEqual(d,dict(frames=2,effect=2.,noise=0.))
  self.assertIsNone(region_score(np.arange(4),[1,2,3,4],[0]*4,[0]*4,0,3))
 def test_grid(self):
  t=np.arange(2400)/24000; a=np.sin(2*np.pi*1000*t)
  c,f,p=spectral_grid(a);self.assertEqual(len(c),17);self.assertEqual(f.shape,(17,16))
  self.assertGreater(p.min(),.4)
 def test_invalid(self):
  with self.assertRaises(ValueError):contrast([[0]],[[0]],[[0]],[[float('nan')]])
  with self.assertRaises(ValueError):spectral_grid([0])
  with self.assertRaises(ValueError):region_score([0],[1],[-1],[1],0,1)
if __name__=='__main__':unittest.main()
