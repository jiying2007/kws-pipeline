import unittest
import numpy as np
from supervised_readout import readout_forward,readout_backward
from numpy_native_trainability import ctc_loss_gradient
class TestSupervisedReadout(unittest.TestCase):
    def test_ctc_finite_difference(self):
        rng=np.random.default_rng(14);x=rng.normal(size=(7,5))
        for kind in ('affine','factorized','mlp'):
            p={'W':rng.normal(size=(5 if kind=='affine'else 3,4))*.1,'c':rng.normal(size=4)*.1}
            if kind!='affine':p.update(A=rng.normal(size=(5,3))*.2,b=rng.normal(size=3)*.1)
            nl=kind=='mlp';lp,h=readout_forward(x,p,nl);_,d=ctc_loss_gradient(lp,[1,2]);g=readout_backward(x,h,d,p,nl)
            for k in p:
                a={j:z.copy()for j,z in p.items()};b={j:z.copy()for j,z in p.items()};i=(0,)*p[k].ndim;a[k][i]+=1e-5;b[k][i]-=1e-5
                u=ctc_loss_gradient(readout_forward(x,a,nl)[0],[1,2])[0];v=ctc_loss_gradient(readout_forward(x,b,nl)[0],[1,2])[0]
                self.assertAlmostEqual(g[k][i],(u-v)/2e-5,places=6)
    def test_factorized_affine_folding(self):
        rng=np.random.default_rng(1);x=rng.normal(size=(8,5));p=dict(A=rng.normal(size=(5,3)),b=rng.normal(size=3),W=rng.normal(size=(3,4)),c=rng.normal(size=4))
        q=dict(W=p['A']@p['W'],c=p['b']@p['W']+p['c'])
        np.testing.assert_allclose(readout_forward(x,p)[0],readout_forward(x,q)[0],atol=1e-12)
if __name__=='__main__':unittest.main()
