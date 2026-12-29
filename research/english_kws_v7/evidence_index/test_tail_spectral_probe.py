import unittest
import numpy as np
from tail_spectral_probe import tail_features

class TailSpectralProbeTests(unittest.TestCase):
    def fixture(self):
        t=np.arange(16000)/16000
        x=np.zeros(len(t))
        x[1600:6000]=.3*np.sin(2*np.pi*400*t[1600:6000])
        x[7500:9500]=.3*np.sin(2*np.pi*4700*t[7500:9500])
        x[9500:12000]=.25*np.sin(2*np.pi*600*t[9500:12000])
        x[12000:14500]=.12*np.sin(2*np.pi*200*t[12000:14500])
        return x
    def test_missing_and_invalid(self):
        self.assertIsNone(tail_features(np.zeros(16000)))
        self.assertIsNone(tail_features(np.sin(2*np.pi*400*np.arange(16000)/16000)))
        for x in (np.zeros((2,500)),np.zeros(10),np.full(500,np.nan)):
            with self.assertRaises(ValueError):tail_features(x)
    def test_known_anchor_and_gain(self):
        x=self.fixture();a=tail_features(x);b=tail_features(x*7)
        self.assertIsNotNone(a)
        self.assertTrue(90<=a['anchor_frame']<=125)
        for k in ('duration','spectral','joint'):
            np.testing.assert_allclose(a[k],b[k],atol=1e-8)
    def test_fixed_hop_padding(self):
        x=self.fixture();a=tail_features(x);b=tail_features(np.pad(x,(800,1600)))
        self.assertEqual(b['anchor_frame']-a['anchor_frame'],10)
        for k in ('duration','spectral','joint'):
            np.testing.assert_allclose(a[k],b[k],atol=1e-8)
    def test_no_tail_is_not_positive(self):
        x=self.fixture();x[9500:]=0
        self.assertIsNone(tail_features(x))
if __name__=='__main__':unittest.main()
