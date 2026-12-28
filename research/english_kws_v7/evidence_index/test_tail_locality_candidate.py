import unittest
import numpy as np
from tail_locality_candidate import tail_features
class TailLocalityTests(unittest.TestCase):
 def fixture(self):
  t=np.arange(16000)/16000;x=np.zeros(len(t))
  x[1600:6000]=.3*np.sin(2*np.pi*400*t[1600:6000])
  x[7500:9500]=.3*np.sin(2*np.pi*4700*t[7500:9500])
  x[9500:12000]=.25*np.sin(2*np.pi*600*t[9500:12000])
  x[12000:14500]=.12*np.sin(2*np.pi*200*t[12000:14500])
  return x[:14500]
 def verify_same(self,a,b):
  self.assertIsNotNone(a);self.assertIsNotNone(b)
  self.assertEqual(a['anchor_frame'],b['anchor_frame'])
  self.assertEqual(a['active_end_frame'],b['active_end_frame'])
  for k in ('duration','spectral','joint'):
   np.testing.assert_allclose(a[k],b[k],atol=1e-9,rtol=0)
 def test_disconnected_suffix(self):
  x=self.fixture();t=np.arange(960)/16000;y=.06*np.sin(2*np.pi*200*t)*np.hanning(960)
  a=tail_features(np.pad(x,(0,4000)))
  for gap in (1280,2240,3200):
   self.verify_same(a,tail_features(np.concatenate([x,np.zeros(gap),y,np.zeros(4000)])))
 def test_genuine_adjacent_tail(self):
  x=self.fixture();t=np.arange(1280)/16000;y=.12*np.sin(2*np.pi*200*t)
  a=tail_features(np.pad(x,(0,4000)));b=tail_features(np.concatenate([x,y,np.zeros(4000)]))
  self.assertIsNotNone(a);self.assertIsNotNone(b)
  self.assertGreater(b['duration'][0],a['duration'][0])
 def test_no_tail_after_frication(self):
  x=self.fixture()[:9500];t=np.arange(960)/16000;y=.06*np.sin(2*np.pi*200*t)
  self.assertIsNone(tail_features(np.concatenate([x,np.zeros(1600),y,np.zeros(4000)])))
