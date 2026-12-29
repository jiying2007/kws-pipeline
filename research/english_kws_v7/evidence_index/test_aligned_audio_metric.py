import unittest
import numpy as np
from aligned_audio_metric import aligned_distance_gradient,distance_cross_entropy
from enrollment_template_dtw import full_dtw,cosine_cost
class AlignedAudioMetricTest(unittest.TestCase):
 def test_gradient(self):
  r=np.random.default_rng(8);a=r.normal(size=(5,4));b=r.normal(size=(6,4));W=r.normal(size=(4,3));v,g,p=aligned_distance_gradient(a,b,W);self.assertAlmostEqual(v,full_dtw(cosine_cost(a@W,b@W))[0],places=12)
  for i,j in np.ndindex(W.shape):
   x=W.copy();y=W.copy();x[i,j]+=1e-5;y[i,j]-=1e-5
   self.assertAlmostEqual(g[i,j],(aligned_distance_gradient(a,b,x,p)[0]-aligned_distance_gradient(a,b,y,p)[0])/2e-5,places=6)
 def test_ce_gradient(self):
  d=np.array([.2,.3,.1]);v,g=distance_cross_entropy(d,1)
  for i in range(3):
   a=d.copy();b=d.copy();a[i]+=1e-5;b[i]-=1e-5;self.assertAlmostEqual(g[i],(distance_cross_entropy(a,1)[0]-distance_cross_entropy(b,1)[0])/2e-5,places=6)
 def test_zero_projection(self):
  with self.assertRaises(ValueError):aligned_distance_gradient([[1,1]],[[1,1]],np.zeros((2,2)))
