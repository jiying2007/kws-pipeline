import unittest,numpy as np
from abx import angular_dtw,credit,choose_windows
class T(unittest.TestCase):
 def test_dtw(self):
  a=np.array([[1.,0.],[0.,1.]])
  self.assertAlmostEqual(angular_dtw(a,a),0)
  self.assertAlmostEqual(angular_dtw(a,np.vstack([a[0],a])),0)
  self.assertAlmostEqual(angular_dtw(a,-a),angular_dtw(-a,a))
 def test_credit(self):
  self.assertEqual([credit(0,1),credit(1,1),credit(1,0)],[1,.5,0])
  with self.assertRaises(ValueError):credit(float('nan'),0)
 def test_window(self):
  a,b=choose_windows(5200,3200,10000,40);self.assertEqual(a[1]-a[0],7);self.assertEqual(b[1]-b[0],7);self.assertTrue(a[1]<=b[0] or b[1]<=a[0])
  self.assertEqual(choose_windows(None,3200,10000,40),(None,None))
if __name__=='__main__':unittest.main()
