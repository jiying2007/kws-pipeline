import unittest
import numpy as np
from verify_model import pair_features,loss_grad
class TestSmallProposalVerifier(unittest.TestCase):
    def test_pair_features_symmetric_embedding_part(self):
        g=np.arange(9);e=np.arange(32);q=np.arange(32)[::-1]
        a=pair_features(g,e,q);b=pair_features(g,q,e);self.assertEqual(a.shape,(73,));np.testing.assert_allclose(a,b)
    def test_three_gradient_arms(self):
        r=np.random.default_rng(9);p=[r.normal(size=(5,3))*.1,r.normal(size=3)*.1,r.normal(size=3)*.1,np.zeros(1)];X=r.normal(size=(7,5));y=np.array([1,0,-1,0,1,-1,0]);target=r.normal(size=7)
        for arm in ('identity','joint','teacher'):
            _,g=loss_grad(p,X,y,target,arm)
            for i,a in enumerate(p):
                for j in np.ndindex(a.shape):
                    q=[x.copy()for x in p];q[i][j]+=1e-6;z=[x.copy()for x in p];z[i][j]-=1e-6
                    self.assertAlmostEqual((loss_grad(q,X,y,target,arm)[0]-loss_grad(z,X,y,target,arm)[0])/2e-6,g[i][j],places=6)
    def test_unlabeled_hard_excluded(self):
        p=[np.ones((2,2))*.1,np.zeros(2),np.ones(2),np.zeros(1)];X=np.array([[1.,2.],[3.,4.]]);y=np.array([1,-1]);t=np.array([0.,1.])
        a,g=loss_grad(p,X,y,t,'identity');X[1]=100.;t[1]=100.;b,h=loss_grad(p,X,y,t,'identity');self.assertEqual(a,b)
        for x,z in zip(g,h):np.testing.assert_allclose(x,z)
if __name__=='__main__':unittest.main()
