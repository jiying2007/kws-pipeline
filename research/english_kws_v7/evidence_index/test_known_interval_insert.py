import unittest,numpy as np
from known_interval_insert import insert_segment,matched_shams
class TestKnownIntervalInsert(unittest.TestCase):
 def test_exact_outside_and_length(self):
  a=np.arange(30,dtype=np.int16);b=np.full(10,1234,np.int16);q=insert_segment(a,b,10,3);self.assertEqual(len(q),40);np.testing.assert_array_equal(q[:10],a[:10]);np.testing.assert_array_equal(q[20:],a[10:]);self.assertEqual(q[10],a[9]);self.assertEqual(q[19],a[10]);np.testing.assert_array_equal(q[13:17],b[3:7])
 def test_shams_match_and_reproduce(self):
  t=np.arange(480);d=np.rint(1200*np.sin(t*.1)).astype(np.int16);a=np.rint(800*np.cos(t*.2)).astype(np.int16);q,r=matched_shams(d,a,1,60);q2,r2=matched_shams(d,a,1,60)
  for x,y in ((q,q2),(r,r2)):
   np.testing.assert_array_equal(x,y);self.assertEqual(len(x),len(d));self.assertLess(abs(np.sqrt(np.mean(x.astype(float)**2))-np.sqrt(np.mean(d.astype(float)**2))),1.)
  self.assertRaises(ValueError,insert_segment,d,a,0,2)
  self.assertRaises(ValueError,matched_shams,np.zeros(10,np.int16),a,1)
