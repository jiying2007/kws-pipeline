import unittest,numpy as np
from pcm_gain_balance import attenuate_pcm16,rotated_gains
class PcmGainBalanceTests(unittest.TestCase):
 def test_exact(self):
  x=np.arange(-32768,32768,dtype=np.int32).astype(np.int16)
  for g in (1,.1,.01):
   np.testing.assert_equal(attenuate_pcm16(x,g),np.rint(x.astype(float)*g).astype(np.int16))
  with self.assertRaises(ValueError):attenuate_pcm16(x,2)
 def test_rotation(self):
  gs=[1.,1.,1.,1.,.1,.1,.01,.01]
  for i in range(8):self.assertEqual(sorted(rotated_gains(gs,i)),sorted(gs))
  for col in range(8):self.assertEqual(sorted(rotated_gains(gs,i)[col]for i in range(8)),sorted(gs))
  with self.assertRaises(ValueError):rotated_gains(gs,-1)
if __name__=='__main__':unittest.main()
