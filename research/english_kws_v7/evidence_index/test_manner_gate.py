import unittest
import numpy as np
from manner_gate import gated_v_peak
def row(m=8,fric=.2):
 a=np.zeros(22);a[m]=1-fric;a[4]=fric;a[9]=a[12]=a[15]=a[21]=1
 return a
class MannerGateTests(unittest.TestCase):
 def test_vowel_false_product(self):
  a=np.array([row(),row()]);self.assertEqual(gated_v_peak(a,1),0.)
 def test_two_consecutive_valid(self):
  a=np.array([row(m=8,fric=.8),row(m=8,fric=.6)]);self.assertAlmostEqual(gated_v_peak(a,1),.7)
 def test_no_nonadjacent_pair(self):
  a=np.array([row(fric=.8),row(),row(fric=.8)]);self.assertEqual(gated_v_peak(a,2),0.)
 def test_mask_no_future(self):
  a=np.array([row(),row(),row(fric=.8),row(fric=.8)]);self.assertEqual(gated_v_peak(a,1),0.)
 def test_bad_group(self):
  a=np.array([row(),row()]);a[0,21]=.5
  with self.assertRaises(ValueError):gated_v_peak(a,1)
if __name__=='__main__':unittest.main()
