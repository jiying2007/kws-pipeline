import unittest
import numpy as np
from representation_alignment import *
class Tests(unittest.TestCase):
 def test_clock(self):
  self.assertEqual(conv_clock([10,3,3,3,3,2,2],[5,2,2,2,2,2,2]),(400,320))
  a,b=align_clock(np.arange(4)[:,None],1.,2.,[0,1.,2.,7.,8.])
  np.testing.assert_allclose(a[:,0],[0,0,.5,3,0]);np.testing.assert_array_equal(b,[0,1,1,1,0])
 def test_pca(self):
  x=np.random.default_rng(4).normal(size=(50,5));w=np.arange(1,51.)
  m,A,v=weighted_pca(x,w,3,0.0);z=(x-m)@A
  np.testing.assert_allclose((z*(w/w.sum())[:,None]).T@z,np.eye(3),atol=1e-12)
 def test_cca(self):
  rng=np.random.default_rng(4);x=rng.normal(size=(100,6));y=x@rng.normal(size=(6,7))+.01*rng.normal(size=(100,7));w=np.ones(100)
  a,A,b,B,s=shared_cca(x,y,w,3,5)
  self.assertGreater(weighted_correlation((x-a)@A,(y-b)@B,w).mean(),.95)
  a,A,b,B,s=shared_cca(x,y,w,3,5,np.roll(np.arange(100),51))
  self.assertLess(abs(weighted_correlation((x-a)@A,(y-b)@B,w).mean()),.6)
 def test_invalid(self):
  with self.assertRaises(ValueError):align_clock([[0]],0,0,[0])
  with self.assertRaises(ValueError):shared_cca(np.eye(4),np.eye(4),np.arange(1,5.),2,3,[1,0,2,3])
 def test_supervised(self):
  rng=np.random.default_rng(3);x=rng.normal(size=(200,6));y=np.eye(3)[np.argmax(x[:,:3],axis=1)]
  m,P,s=supervised_projection(x,y,np.ones(len(x)),2)
  self.assertEqual(P.shape,(6,2));self.assertGreater(np.sum(P[:3]**2),1.7)
  with self.assertRaises(ValueError):supervised_projection(x,y*2,np.ones(len(x)),2)
if __name__=='__main__':unittest.main()
