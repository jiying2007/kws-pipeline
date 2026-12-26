import unittest
import numpy as np
from gru_history_counterfactual import recurrent_hidden
from numpy_native_trainability import NativeNumpy
class TestGRUHistoryCounterfactual(unittest.TestCase):
 def test_native_clock_and_reset(self):
  rng=np.random.default_rng(661);H,D=4,3
  p={'conv.weight':rng.normal(size=(H,D,3))*.1,'conv.bias':rng.normal(size=H)*.1,'gru.weight_ih_l0':rng.normal(size=(3*H,H))*.2,'gru.weight_hh_l0':rng.normal(size=(3*H,H))*.2,'gru.bias_ih_l0':np.zeros(3*H),'gru.bias_hh_l0':np.zeros(3*H),'out.weight':rng.normal(size=(5,H)),'out.bias':np.zeros(5)}
  m=NativeNumpy(p);_,c=m.forward(rng.normal(size=(1,15,D)));a=c[2][0];h=c[3][0,1:]
  np.testing.assert_allclose(recurrent_hidden(a,p),h,atol=1e-12)
  r=recurrent_hidden(a,p,reset_tick=6);np.testing.assert_allclose(r[:6],h[:6],atol=1e-12);np.testing.assert_allclose(r[6:],recurrent_hidden(a[6:],p),atol=1e-12)
  self.assertGreater(np.max(abs(r[6:]-h[6:])),1e-5)
 def test_invalid(self):
  p={'gru.weight_hh_l0':np.zeros((3,1))}
  with self.assertRaises(ValueError):recurrent_hidden(np.ones((3,1)),p,reset_tick=3)
if __name__=='__main__':unittest.main()
