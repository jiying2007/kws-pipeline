import unittest,numpy as np
from vowel_local_features import local_features
class VowelLocalTests(unittest.TestCase):
 def test_bounds_and_external_suffix(self):
  sr=16000;t=np.arange(3200)/sr;x=.3*np.sin(2*np.pi*500*t)+.15*np.sin(2*np.pi*1500*t)
  a=local_features(x,sr,200,2800);self.assertIsNotNone(a)
  b=local_features(np.r_[x,100*np.sin(2*np.pi*800*t)],sr,200,2800)
  np.testing.assert_array_equal(a['spectral'],b['spectral'])
  self.assertIsNone(local_features(x,sr,200,300))
  with self.assertRaises(ValueError):local_features(x,sr,-1,200)
 def test_known_resonator(self):
  rng=np.random.default_rng(42);sr=16000;roots=[]
  for f,b in ((550,70),(1800,100),(2800,150)):
   q=np.exp((-np.pi*b+2j*np.pi*f)/sr);roots.extend([q,q.conjugate()])
  co=np.poly(roots).real;x=rng.normal(size=6000);y=np.zeros_like(x)
  for i in range(len(co),len(y)):y[i]=x[i]-co[1:]@y[i-len(co)+1:i][::-1]
  r=local_features(y,sr,1000,5500);self.assertIsNotNone(r['formant'])
  self.assertLess(abs(r['formant'][0]-550),200)
  self.assertLess(abs(r['formant'][1]-1800),300)
