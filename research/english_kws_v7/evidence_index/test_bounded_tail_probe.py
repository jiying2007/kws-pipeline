import unittest
import numpy as np
from bounded_tail_probe import bounded_tail_features
class BoundedTailProbeTests(unittest.TestCase):
 def fixture(self):
  t=np.arange(16000)/16000;x=np.zeros(len(t))
  x[1600:6000]=.3*np.sin(2*np.pi*400*t[1600:6000])
  x[7500:9500]=.3*np.sin(2*np.pi*4700*t[7500:9500])
  x[9500:12000]=.25*np.sin(2*np.pi*600*t[9500:12000])
  x[12000:14500]=.12*np.sin(2*np.pi*200*t[12000:14500])
  return x
 def test_bounded_suffix_isolation(self):
  x=self.fixture();a=bounded_tail_features(x,0,len(x));self.assertIsNotNone(a)
  t=np.arange(1600)/16000
  y=bounded_tail_features(np.concatenate([x,30*np.sin(2*np.pi*350*t)]),0,len(x))
  self.assertEqual(a['anchor_frame'],y['anchor_frame'])
  for k in ('duration','spectral','joint'):np.testing.assert_array_equal(a[k],y[k])
 def test_invalid_bounds(self):
  x=np.zeros(3200)
  for lo,hi in [(-1,1000),(0,3201),(1000,200),(0,100),(True,2000),(0,1000.)]:
   with self.assertRaises(ValueError):bounded_tail_features(x,lo,hi)
 def test_expanded_interval_is_not_invariant_by_design(self):
  x=self.fixture();end=14500;t=np.arange(1600)/16000
  y=np.concatenate([x[:end],.12*np.sin(2*np.pi*200*t),np.zeros(3200)])
  a=bounded_tail_features(y,0,end);b=bounded_tail_features(y,0,len(y))
  self.assertIsNotNone(a);self.assertIsNotNone(b)
  self.assertGreater(b['duration'][0],a['duration'][0])
