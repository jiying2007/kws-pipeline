import unittest,numpy as np
from causal_widen import widen_conv_gru
from numpy_native_trainability import NativeNumpy
class TestCausalWiden(unittest.TestCase):
 def setUp(self):
  r=np.random.default_rng(17); h=4
  self.p={k:r.normal(0,.3,s) for k,s in [('conv.weight',(h,3,3)),('conv.bias',(h,)),('gru.weight_ih_l0',(3*h,h)),('gru.weight_hh_l0',(3*h,h)),('gru.bias_ih_l0',(3*h,)),('gru.bias_hh_l0',(3*h,)),('out.weight',(5,h)),('out.bias',(5,))]}
  self.x=r.normal(size=(2,9,3))
 def test_exact_and_prefix(self):
  a=NativeNumpy(self.p); b=NativeNumpy(widen_conv_gru(self.p,9))
  for t in range(1,10):
   x=self.x[:,:t];np.testing.assert_allclose(a.forward(x)[0],b.forward(x)[0],atol=3e-14,rtol=0)
 def test_new_channels_active(self):
  b=NativeNumpy(widen_conv_gru(self.p,9));lp,c=b.forward(self.x)
  g=b.backward(np.exp(lp)-np.eye(5)[np.zeros(lp.shape[:2],int)],c)
  self.assertGreater(np.linalg.norm(g['out.weight'][:,4:]),1e-8)
  self.assertGreater(np.linalg.norm(c[3][:,:,4:]),1e-8)
  b.update(g);lp,c=b.forward(self.x);g=b.backward(np.exp(lp)-np.eye(5)[np.zeros(lp.shape[:2],int)],c)
  self.assertGreater(np.linalg.norm(g['conv.weight'][4:]),1e-8)
 def test_invalid(self):
  with self.assertRaises(ValueError):widen_conv_gru(self.p,4)
if __name__=='__main__':unittest.main()
