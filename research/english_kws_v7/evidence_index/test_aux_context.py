import unittest
import numpy as np
from aux_context import *
class TestAuxContext(unittest.TestCase):
 def test_mean_and_gradient(self):
  x=np.arange(12,dtype=float).reshape(4,3)
  for d in ('past','future'):
   z,b=context_mean(x,2,d);g=np.random.default_rng(2).normal(size=z.shape)
   analytic=context_mean_backward(g,b)
   for i in np.ndindex(x.shape):
    a=x.copy();a[i]+=1e-5;c=x.copy();c[i]-=1e-5
    v=np.sum((context_mean(a,2,d)[0]-context_mean(c,2,d)[0])*g)/2e-5
    self.assertAlmostEqual(analytic[i],v,places=7)
  np.testing.assert_array_equal(context_mean(x,2,'future')[0][-1,3:],0)
 def test_topology_gradient(self):
  rng=np.random.default_rng(3);x=rng.normal(size=(7,3));y=rng.normal(size=(7,4));k=np.array([1,1,0,1,1,1,1],bool)
  loss,g=temporal_cosine_loss(x,y,k,3)
  for i in np.ndindex(x.shape):
   a=x.copy();a[i]+=1e-5;b=x.copy();b[i]-=1e-5
   self.assertAlmostEqual(g[i],(temporal_cosine_loss(a,y,k,3)[0]-temporal_cosine_loss(b,y,k,3)[0])/2e-5,places=7)
  self.assertGreater(loss,0);self.assertTrue(np.isfinite(g).all());self.assertTrue(np.all(g[~k]==0))
 def test_identical(self):
  x=np.arange(1,19,dtype=float).reshape(6,3);v,g=temporal_cosine_loss(x,x,[1]*6)
  self.assertEqual(v,0);self.assertTrue(np.all(g==0))
