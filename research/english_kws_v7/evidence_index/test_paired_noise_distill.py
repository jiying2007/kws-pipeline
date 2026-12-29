import unittest,numpy as np
from paired_noise_distill import select_teacher,minimum_ctc_frames,conservative_cut
class Tests(unittest.TestCase):
 def test_pair(self):
  a=np.ones((2,3));b=np.zeros((2,3))
  np.testing.assert_array_equal(select_teacher(a,b,True,True),a)
  np.testing.assert_array_equal(select_teacher(a,b,True,False),b)
  np.testing.assert_array_equal(select_teacher(a,b,False,False),a)
 def test_bad_geometry(self):
  with self.assertRaises(ValueError):select_teacher(np.ones((2,3)),np.ones((3,3)),True,True)
 def test_bad_data(self):
  with self.assertRaises(ValueError):select_teacher(np.ones((2,3)),np.full((2,3),np.nan),True,True)
 def test_ctc(self):
  self.assertEqual(minimum_ctc_frames([1,2,2,3]),5)
  with self.assertRaises(ValueError):minimum_ctc_frames([1,0])
 def test_cut(self):
  self.assertEqual(conservative_cut(-5.,-4.),-4.)
  self.assertEqual(conservative_cut(-3.,-4.),-3.)
  self.assertIsNone(conservative_cut(-1.,None))
  self.assertEqual(conservative_cut(None,-4.),-4.)
if __name__=='__main__':unittest.main()
