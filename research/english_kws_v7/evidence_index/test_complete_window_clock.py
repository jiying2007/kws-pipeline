import unittest,numpy as np
from complete_window_clock import complete_window_clock,causal_available
class CompleteWindowClockTests(unittest.TestCase):
 def test_prefix(self):
  s,c,r=complete_window_clock(10000)
  for n in [0,1919,1920,3199,3200,6000,9999,10000]:
   a,b,d=complete_window_clock(n);k=causal_available(r,n);np.testing.assert_array_equal(b,c[:k]);np.testing.assert_array_equal(d,r[:k]);self.assertTrue((d<=n).all())
 def test_release_and_delay(self):
  s,c,r=complete_window_clock(3200);np.testing.assert_array_equal(c,[440,760,1080,1400,1720,2040,2360,2680]);np.testing.assert_array_equal(r,[1920]*4+[3200]*4);self.assertEqual(int((r-c).max()),1480)
 def test_bad(self):
  for q in [dict(hop=1),dict(first=22),dict(window=0)]:
   with self.assertRaises(ValueError):complete_window_clock(3200,**q)
if __name__=='__main__':unittest.main()
