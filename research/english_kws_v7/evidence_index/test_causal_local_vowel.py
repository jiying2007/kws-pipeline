import unittest,numpy as np
from causal_local_vowel import frame_features,causal_windows,weighted_ridge,ridge_scores,decisions,decode_events
class CausalLocalVowelTest(unittest.TestCase):
 def test_prefix(self):
  rng=np.random.default_rng(4);x=rng.integers(-10000,10000,4000,dtype=np.int16);y=np.r_[x,rng.integers(-10000,10000,2000,dtype=np.int16)]
  for adapt in (False,True):
   a=causal_windows(*frame_features(x),adapt=adapt);b=causal_windows(*frame_features(y),adapt=adapt)
   for u,v in zip(a,b):np.testing.assert_allclose(u,v[:len(u)],atol=1e-10)
  self.assertEqual(a[-1][0],1040)
 def test_ridge(self):
  x=np.array([[-2],[-1],[1],[2],[0],[0.1]]);y=np.array([0,0,1,1,2,2]);m=weighted_ridge(x,y);self.assertEqual(ridge_scores(x,m).shape,(6,3))
  with self.assertRaises(ValueError):weighted_ridge(x[:-2],y[:-2])
 def test_explicit_other(self):
  s=np.array([[.8,.1,.1],[.6,.5,0],[.3,.2,.5],[.7,.2,.3]]);self.assertEqual(decisions(s,[1,1,1,0],margin=.11).tolist(),[0,-1,-1,-1])
 def test_persistence_rearm(self):
  r=[0,0,0,0,-1,-1,0,0,0,-1,-1,-1,0,0,0,1,1,1];t=np.arange(len(r))*160+1040;self.assertEqual(decode_events(r,t),[(1360,0),(3280,0),(3760,1)])
