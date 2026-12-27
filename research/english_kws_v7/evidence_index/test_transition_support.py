import unittest,numpy as np
from transition_support import transition_footprint,bounded_transition_features
from local_transition_features import transition_features
class TransitionSupportTests(unittest.TestCase):
 def setUp(self):
  self.x=.02*np.sin(2*np.pi*200*np.arange(4000)/16000)
 def test_counterexample_and_explicit_context(self):
  x=self.x;y=x.copy();y[960:1280]*=10
  a=transition_features(x,16000,1600,1920,2560);b=transition_features(y,16000,1600,1920,2560)
  self.assertAlmostEqual(b['raw'][0]-a['raw'][0],20)
  self.assertAlmostEqual(b['normalized'][0]-a['normalized'][0],20)
  self.assertTrue(np.array_equal(x[1600:2560],y[1600:2560]))
  f=transition_footprint(16000,1600,1920,2560)
  self.assertTrue(f['uses_outside_annotation'])
  self.assertEqual(f['frames'][0],(960,1280))
  self.assertIsNone(bounded_transition_features(x,16000,1600,1920,2560,context_start=1600,context_end=2560,available_until=2560))
 def test_delayed_decision_and_isolation(self):
  x=self.x;f=transition_footprint(16000,1600,1920,2560);lo,hi=f['read_start'],f['read_end']
  a=bounded_transition_features(x,16000,1600,1920,2560,context_start=lo,context_end=hi,available_until=hi)
  self.assertIsNotNone(a)
  self.assertIsNone(bounded_transition_features(x,16000,1600,1920,2560,context_start=lo,context_end=hi,available_until=hi-1))
  y=x.copy();y[:lo]=100;y[hi:]=np.nan
  b=bounded_transition_features(y,16000,1600,1920,2560,context_start=lo,context_end=hi,available_until=hi)
  for k in a:np.testing.assert_array_equal(a[k],b[k])
 def test_deletion_and_short_reference(self):
  f=transition_footprint(16000,1600,1600,2560);self.assertIsNotNone(f)
  self.assertGreater(f['frame_end'],1600)
  self.assertIsNone(transition_footprint(16000,1600,1600,1650))
  with self.assertRaises(ValueError):transition_footprint(16000,1700,1600,2560)
 def test_frame_extension_beyond_vowel(self):
  f=transition_footprint(16000,1600,1600,1950)
  self.assertIsNotNone(f);self.assertGreater(f['frame_end'],1950)
  self.assertGreater(f['earliest_decision_sample'],1950)
