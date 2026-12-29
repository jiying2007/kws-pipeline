import unittest
import numpy as np
from prefix_peak_alignment import stable_peaks,band
class PrefixPeakAlignmentTests(unittest.TestCase):
 def test_matching(self):
  a=np.full((10,4),-10.);a[:,0]=0.;a[1,1]=5.;a[2,1]=6.;a[4,2]=6.;a[8,3]=6.
  b=np.full((13,4),-10.);b[:,0]=0.;b[3,1]=6.;b[5,2]=6.;b[9,3]=6.
  self.assertEqual([x[:3]for x in stable_peaks(a,b,{1,2,3},tail=3)],[(2,3,1),(4,5,2)])
 def test_bounds(self):
  self.assertEqual(band(0,1000,5),(0,2));self.assertIsNone(band(20,1000,5));self.assertEqual(band(4,2000,100),(4,5))
if __name__=='__main__':unittest.main()
