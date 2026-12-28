import unittest
import numpy as np
from word_embedding_loss import *
class WordEmbeddingLossTests(unittest.TestCase):
    def test_symmetric_gradient(self):
        z=np.random.default_rng(4).normal(size=(6,4));e,n=normalize(z);l,g=crossroot_loss(e);dz=normalize_backward(e,n,g)
        for idx in [(0,0),(1,3),(3,1),(5,2)]:
            a=z.copy();b=z.copy();a[idx]+=1e-5;b[idx]-=1e-5
            d=(crossroot_loss(normalize(a)[0])[0]-crossroot_loss(normalize(b)[0])[0])/2e-5
            self.assertAlmostEqual(dz[idx],d,places=6)
    def test_teacher_gradient(self):
        z=np.random.default_rng(5).normal(size=(6,4));e,n=normalize(z);y=normalize(z[:,::-1])[0];l,g=teacher_loss(e,y);d=normalize_backward(e,n,g)
        x=z.copy();x[0,1]+=1e-5;a=z.copy();a[0,1]-=1e-5
        self.assertAlmostEqual(d[0,1],(teacher_loss(normalize(x)[0],y)[0]-teacher_loss(normalize(a)[0],y)[0])/2e-5,places=7)
    def test_role_and_unrelated_negatives(self):
        x=np.eye(4);e=np.r_[x,x];l,_=crossroot_loss(e);bad=np.r_[x,x[::-1]];self.assertLess(l,crossroot_loss(bad)[0])
        with self.assertRaises(ValueError):crossroot_loss(np.zeros((5,4)))
if __name__=='__main__':unittest.main()
