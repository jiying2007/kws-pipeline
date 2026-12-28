import unittest,numpy as np
from prefix_refresh import refresh_plan,stitch_available,center_on_valid,offline_past_center_control
class TestPrefixRefresh(unittest.TestCase):
 def test_fixed_schedule(self):
  self.assertEqual(refresh_plan(3500,6),[(0,880),(2,2160),(4,3440)])
  self.assertEqual(refresh_plan(3000,6),[(0,880),(2,2160),(4,3000)])
 def test_hold_is_past_only(self):
  a,m=stitch_available([0,2,4],[[1,2],[3,4],[5,6]],np.array([True,False,True]),5)
  np.testing.assert_array_equal(a,[[1,2],[1,2],[3,4],[3,4],[5,6]])
  np.testing.assert_array_equal(m,[1,1,0,0,1])
  with self.assertRaises(ValueError):stitch_available([0,3],[[1],[2]],np.array([True,True]),4)
 def test_center(self):
  np.testing.assert_array_equal(center_on_valid([[1,2],[9,9],[3,6]],[1,0,1]),[[-1,-2],[0,0],[1,2]])

 def test_offline_center_control(self):
  a,m=offline_past_center_control(np.arange(1,6,dtype=float)[:,None],np.ones(5,bool))
  np.testing.assert_array_equal(a[:,0],[0,0,1,1,2]);self.assertTrue(m.all())
