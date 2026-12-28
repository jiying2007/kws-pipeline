import unittest,importlib.util
try:
 import torch,torchaudio
except (ImportError,OSError):torch=None
if torch is not None:from kaldi_pcm_frontend import fbank_pcm16
@unittest.skipIf(torch is None,'torch and torchaudio required')
class KaldiFrontend(unittest.TestCase):
 def test_shape_and_rng(self):
  # Zero-valued numeric feature fixture, no audio playback/file generation.
  b=bytes(2*800);state=torch.random.get_rng_state().clone()
  z=fbank_pcm16(b);self.assertEqual(tuple(z.shape),(3,80))
  a=fbank_pcm16(b,1.,9);c=fbank_pcm16(b,1.,9)
  self.assertTrue(torch.equal(a,c));self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
 def test_bad(self):
  with self.assertRaises(ValueError):fbank_pcm16(b'abc')
  with self.assertRaises(ValueError):fbank_pcm16(bytes(800),2.)
if __name__=='__main__':unittest.main()
