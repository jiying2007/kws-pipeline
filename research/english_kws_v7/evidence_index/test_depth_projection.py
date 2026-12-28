import unittest
import numpy as np
from depth_projection import fit_projection,project
class DepthProjectionTests(unittest.TestCase):
 def test_whiten(self):
  rng=np.random.default_rng(7);x=rng.normal(size=(200,12))*np.arange(1,13);m,w,d=fit_projection(x,8);z=project(x,m,w)
  np.testing.assert_allclose(z.mean(0),0,atol=1e-6);np.testing.assert_allclose(np.cov(z,rowvar=False),np.eye(8),atol=1e-6)
  self.assertTrue(np.all(d[:-1]>=d[1:]));self.assertTrue(np.all(w[np.argmax(abs(w),axis=0),np.arange(8)]>=0))
 def test_hold_does_not_refit(self):
  x=np.arange(30,dtype=float).reshape(10,3);m,w,d=fit_projection(x,2);a=project(x,m,w);b=project(x+100,m,w);self.assertFalse(np.array_equal(a,b));self.assertTrue(np.isfinite(b).all())
 def test_invalid(self):
  for x,r in [(np.zeros((1,3)),2),(np.zeros((3,3)),4),(np.array([[1,np.nan],[2,3]]),1)]:
   with self.assertRaises(ValueError):fit_projection(x,r)
if __name__=='__main__':unittest.main()
