import unittest,numpy as np
from onset_acoustic_probe import lpc_formants,onset_features
class OnsetAcousticProbeTest(unittest.TestCase):
 def test_silence_no_formant(self):
  f,s=lpc_formants(np.zeros(400));self.assertEqual(f.tolist(),[0,0,0]);self.assertEqual(s.tolist(),[0,0,0])
 def test_shapes(self):
  t=np.arange(6400)/16000;x=np.rint(10000*np.sin(2*np.pi*220*t)).astype(np.int16);r=onset_features(x,2000);self.assertEqual(r['spectral'].shape,(140,));self.assertEqual(r['physical'].shape,(77,));self.assertEqual(r['joint'].shape,(217,));self.assertTrue(np.isfinite(r['joint']).all());self.assertIsNone(onset_features(x,0))
