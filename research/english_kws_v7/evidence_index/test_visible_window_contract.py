import unittest,numpy as np
from visible_window_contract import visible_window,aligned_prefix_targets
class VisibleWindowContractTests(unittest.TestCase):
 def test_suffix_invariance(self):
  p=np.arange(100);x=visible_window(p,70,20,70,60);p[70:]=-1;np.testing.assert_array_equal(x,visible_window(p,70,20,70,60))
 def test_reject(self):
  for cut,lo,now,maxn in [(71,20,70,60),(70,0,70,60),(10,10,10,60)]:
   with self.assertRaises(ValueError):visible_window(np.arange(100),cut,lo,now,maxn)
 def test_prefix_align(self):
  self.assertEqual(aligned_prefix_targets(np.ones((20,672)),np.ones((20,127))),20)
  with self.assertRaises(ValueError):aligned_prefix_targets(np.ones((21,672)),np.ones((20,127)))
if __name__=='__main__':unittest.main()
