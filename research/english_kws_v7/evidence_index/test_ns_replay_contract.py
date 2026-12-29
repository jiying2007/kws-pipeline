import unittest,numpy as np
from ns_replay import delayed_bypass,aligned_pcm,available_cut
class Contract(unittest.TestCase):
 def test_delay(self):
  x=np.arange(640,dtype=np.int16);b=delayed_bypass(np.pad(x.astype(np.float32)/32768,(0,160)))
  np.testing.assert_array_equal(aligned_pcm(b),x)
 def test_available(self):
  for cut in range(1,801):
   t=available_cut(cut)
   self.assertEqual(t%160,0);self.assertGreaterEqual(t,cut+160);self.assertLess(t,cut+320)
 def test_sample_domain(self):
  np.testing.assert_array_equal(aligned_pcm(np.r_[np.zeros(160),[-2,-1,0,1,2]]),[-32768,-32768,0,32767,32767])
 def test_same_cut(self):
  self.assertEqual(available_cut(1600),1760)
  self.assertEqual(available_cut(1601),1920)
if __name__=='__main__':unittest.main()
