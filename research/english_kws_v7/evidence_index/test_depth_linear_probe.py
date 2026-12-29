import unittest
import numpy as np
from depth_linear_probe import fit,infer
class DepthLinearProbeTests(unittest.TestCase):
 def test_logit_shift_invariance(self):
  r=np.random.default_rng(2);x=r.normal(size=(100,7));y=r.normal(size=(100,5));w,b=fit(x,y);v,c=fit(x,y+r.normal(size=(100,1)));np.testing.assert_allclose(w,v,atol=1e-6);np.testing.assert_allclose(b,c,atol=1e-6)
  np.testing.assert_allclose(np.exp(infer(x,w,b)).sum(1),1,atol=2e-7)
 def test_linear_truth(self):
  r=np.random.default_rng(1);x=r.normal(size=(200,8));y=x@r.normal(size=(8,4))+r.normal(size=4);w,b=fit(x,y,1e-8);z=y-np.logaddexp.reduce(y,axis=1,keepdims=True);np.testing.assert_allclose(infer(x,w,b),z,atol=1e-5)
 def test_invalid(self):
  with self.assertRaises(ValueError):fit(np.ones((3,4)),np.ones((2,5)))
  with self.assertRaises(ValueError):fit(np.ones((3,4)),np.ones((3,5)),0)
if __name__=='__main__':unittest.main()
