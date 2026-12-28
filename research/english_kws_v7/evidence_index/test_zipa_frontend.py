import unittest,importlib.util,numpy as np
from zipa_frontend import fbank_native,fbank_numpy
class ZipaFrontendTests(unittest.TestCase):
 def test_silence(self):
  p=np.zeros(1600,np.int16);x=fbank_numpy(p);np.testing.assert_allclose(x,np.log(np.finfo(np.float32).eps))
 @unittest.skipUnless(importlib.util.find_spec("kaldi_native_fbank"),"Optional pinned native frontend dependency; install for parity")
 def test_reference(self):
  rng=np.random.default_rng(1134);p=rng.integers(-16000,16000,4123,dtype=np.int16)
  np.testing.assert_allclose(fbank_native(p),fbank_numpy(p),atol=2e-4,rtol=2e-5)
 def test_short(self):
  with self.assertRaises(ValueError):fbank_numpy(np.zeros(399,np.int16))
if __name__=='__main__':unittest.main()
