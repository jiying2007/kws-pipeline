import unittest,numpy as np
from position_path import position_features
class PositionPathTest(unittest.TestCase):
 def test_repeated_needs_blank(self):
  self.assertIsNone(position_features(np.zeros((2,4)),[1,1]))
  self.assertIsNotNone(position_features(np.zeros((3,4)),[1,1]))
 def test_weak_position(self):
  x=np.full((3,4),-6.); x[np.arange(3),[1,2,3]]=0
  good=position_features(x,[1,2,3]);bad=position_features(x,[1,3,2])
  self.assertGreater(good[4],bad[4])
 def test_no_suffix(self):
  x=np.random.default_rng(1).normal(size=(12,6))
  a=position_features(x[:8],[2,3,4]);x[8:]=100
  np.testing.assert_array_equal(a,position_features(x[:8],[2,3,4]))
 def test_bad(self):
  with self.assertRaises(ValueError):position_features(np.zeros((3,4)),[0])
 def test_batch(self):
  from position_path import batch_position_features
  x=np.random.default_rng(42).normal(size=(17,13,8))
  for q in ([1,1,2],[5,3,7,3]):
   np.testing.assert_allclose(batch_position_features(x,q),np.stack([position_features(a,q) for a in x]),atol=1e-12)
 def test_trace_matches_summary(self):
  from position_path import position_trace
  x=np.random.default_rng(390).normal(size=(20,7));q=[2,2,3,4]
  a=np.array(position_trace(x,q));f=position_features(x,q)
  self.assertTrue(np.all(np.diff(a[:,0])>0))
  np.testing.assert_allclose([a[:,1].mean(),a[:,1].min(),a[:,2].mean(),a[:,2].min()],f[1:5])
