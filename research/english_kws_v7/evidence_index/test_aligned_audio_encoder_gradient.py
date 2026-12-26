import unittest
import numpy as np
from aligned_audio_encoder_gradient import aligned_inputs_gradient,paired_margin_loss
from aligned_audio_metric import aligned_distance_gradient
class AlignedAudioEncoderGradientTest(unittest.TestCase):
 def test_both_input_gradients(self):
  r=np.random.default_rng(12);a=r.normal(size=(4,3));b=r.normal(size=(5,3));W=r.normal(size=(3,2));v,ga,gb,gw,p=aligned_inputs_gradient(a,b,W);v0,g0,_=aligned_distance_gradient(a,b,W,p);self.assertAlmostEqual(v,v0);np.testing.assert_allclose(gw,g0)
  for k,x,g in [(0,a,ga),(1,b,gb)]:
   for i,j in np.ndindex(x.shape):
    u=x.copy();w=x.copy();u[i,j]+=1e-5;w[i,j]-=1e-5
    ap=[a,b,W,p];am=[a,b,W,p];ap[k]=u;am[k]=w
    self.assertAlmostEqual(g[i,j],(aligned_inputs_gradient(*ap)[0]-aligned_inputs_gradient(*am)[0])/2e-5,places=6)
 def test_margin_loss_gradient(self):
  l,g,h=paired_margin_loss(.2,.3);eps=1e-5
  self.assertLess(g,0);self.assertGreater(h,0);self.assertAlmostEqual(g,(paired_margin_loss(.2+eps,.3)[0]-paired_margin_loss(.2-eps,.3)[0])/(2*eps),places=6)
