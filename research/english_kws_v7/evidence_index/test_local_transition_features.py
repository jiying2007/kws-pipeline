import unittest,numpy as np
from local_transition_features import transition_features
class TransitionFeatureTests(unittest.TestCase):
 def fixture(self):
  sr=16000;t=np.arange(5000)/sr
  return .2*np.sin(2*np.pi*170*t)+.1*np.sin(2*np.pi*700*t)+.05*np.sin(2*np.pi*1900*t)
 def test_locality(self):
  x=self.fixture();a=transition_features(x,16000,1800,2600,4000)
  self.assertIsNotNone(a)
  y=x.copy();y[:1200]=13;y[3700:]=15
  b=transition_features(y,16000,1800,2600,4000)
  for k in a:np.testing.assert_array_equal(a[k],b[k])
 def test_relative_gain(self):
  x=self.fixture();a=transition_features(x,16000,1800,2600,4000)
  b=transition_features(2*x,16000,1800,2600,4000)
  np.testing.assert_allclose(a['normalized'],b['normalized'],atol=1e-7)
  self.assertGreater(np.max(np.abs(a['raw']-b['raw'])),5.9)
 def test_invalid_or_missing_reference(self):
  x=self.fixture()
  self.assertIsNone(transition_features(x,16000,1800,2600,2700))
  self.assertIsNone(transition_features(x,16000,1800,1800,1900))
  with self.assertRaises(ValueError):transition_features(x,16000,1800,1700,4000)
  with self.assertRaises(ValueError):transition_features(x,16000,1800,2600,6000)
 def test_actual_deletion_is_zero_span_not_automatic_reject(self):
  x=self.fixture();a=transition_features(x,16000,2200,2200,4000)
  self.assertIsNotNone(a)
