import unittest,numpy as np
from weak_vowel_diagnostic import deletion_margin,pcm_tail_features
class WeakVowelDiagnosticTest(unittest.TestCase):
 def test_deletion_direction(self):
  f=np.full((8,4),-8.);f[np.arange(8),[0,1,0,2,0,3,0,0]]=8
  self.assertGreater(deletion_margin(f,[[1,2,3]],-2)[0],0)
  f[3]=[-0.1,-8,-8,-8]
  self.assertLess(deletion_margin(f,[[1,2,3]],-2)[0],0)
 def test_duplicate_paths(self):
  p=np.random.default_rng(42).normal(size=(12,5));self.assertEqual(deletion_margin(p,[[1,2,3],[1,2,3]],1),deletion_margin(p,[[1,2,3]],1))
 def test_acoustic_features(self):
  x=np.rint(12000*np.sin(2*np.pi*180*np.arange(16000)/16000)).astype(np.int16);a=pcm_tail_features(x)
  self.assertGreater(np.median(a['periodicity']),.7);self.assertLess(np.median(a['mid_low_db']),-20)
  with self.assertRaises(ValueError):pcm_tail_features(np.zeros(16000,dtype=np.int16))
