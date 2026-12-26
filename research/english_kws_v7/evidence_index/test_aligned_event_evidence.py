import unittest,numpy as np
from aligned_event_evidence import aggregate_state_evidence,bag_event_loss,smooth_max_bag
class TestAlignedEventEvidence(unittest.TestCase):
 def test_bag_finite_difference_and_duplicate(self):
  z=np.array([-2.,.4,1.3]);a=np.array([.4,1.,-.2]);f,g=bag_event_loss(z,1)
  self.assertAlmostEqual((bag_event_loss(z+1e-5*a,1)[0]-bag_event_loss(z-1e-5*a,1)[0])/2e-5,float(g@a),places=8)
  self.assertAlmostEqual(smooth_max_bag(z)[0],smooth_max_bag(np.tile(z,2))[0]);self.assertRaises(ValueError,bag_event_loss,[],1)
 def test_suffix(self):
  a=np.array([[1.,2.],[2.,3.],[3.,4.]])
  f=aggregate_state_evidence(a);g=aggregate_state_evidence(a[::-1])
  np.testing.assert_array_equal(f[:4],g[:4]);self.assertFalse(np.array_equal(f,g))
 def test_hard_bag(self):
  from aligned_event_evidence import hard_bag_event_loss
  a,g=hard_bag_event_loss(np.array([-1.,3.,3.]),0)
  self.assertEqual(np.count_nonzero(g),1);self.assertGreater(g[1],0)
  self.assertAlmostEqual(a,np.logaddexp(0,3))
