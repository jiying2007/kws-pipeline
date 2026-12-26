import unittest,numpy as np
from local_vowel_probe import features,ridge_fit,predict
class LocalVowelProbeTest(unittest.TestCase):
 def test_silence(self):self.assertIsNone(features(np.zeros(16000,dtype=np.int16)))
 def test_feature_shape(self):
  x=np.rint(10000*np.sin(2*np.pi*200*np.arange(16000)/16000)).astype(np.int16);f=features(x);self.assertEqual(f['ordered'].shape,(100,));self.assertEqual(f['pooled'].shape,(20,));self.assertEqual(f['interval'][1]-f['interval'][0],5)
 def test_fit_fixed(self):
  x=np.array([[-2],[-1],[1],[2]]);y=np.array([-1,-1,1,1]);model=ridge_fit(x,y);self.assertTrue(np.all(predict(x,model)*y>0));self.assertAlmostEqual(predict(np.array([0]),model),0)
  with self.assertRaises(ValueError):ridge_fit(x,np.ones(4))
