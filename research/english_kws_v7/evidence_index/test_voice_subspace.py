import unittest
import numpy as np
from voice_subspace import unit,fit_subspace,transform,supervised_voice_loss,covariance_loss
class TestVoiceSubspace(unittest.TestCase):
    def test_controlled_offset(self):
        x=np.array([[1,0,0],[1,0,4],[0,1,0],[0,1,4],[-1,-1,0],[-1,-1,4]],float);identity=np.repeat(np.arange(3),2);voice=np.tile([0,1],3)
        p,_=fit_subspace(x,identity,voice,True,dim=2);self.assertEqual(len(p['nuisance']),1);z=transform(x,p,2)
        np.testing.assert_allclose(z[::2],z[1::2],atol=1e-12)
    def test_voice_grad(self):
        r=np.random.default_rng(11);x=r.normal(size=(6,3));y=np.array([0,0,1,1,2,2]);_,g=supervised_voice_loss(x,y)
        for i in np.ndindex(x.shape):
            a=x.copy();b=x.copy();a[i]+=1e-6;b[i]-=1e-6
            self.assertAlmostEqual((supervised_voice_loss(a,y)[0]-supervised_voice_loss(b,y)[0])/2e-6,g[i],places=5)
    def test_covariance_grad(self):
        r=np.random.default_rng(12);a=r.normal(size=(5,3));b=r.normal(size=(5,2));_,ga,gb=covariance_loss(a,b)
        for i in np.ndindex(a.shape):
            x=a.copy();y=a.copy();x[i]+=1e-6;y[i]-=1e-6
            self.assertAlmostEqual((covariance_loss(x,b)[0]-covariance_loss(y,b)[0])/2e-6,ga[i],places=6)
        for i in np.ndindex(b.shape):
            x=b.copy();y=b.copy();x[i]+=1e-6;y[i]-=1e-6
            self.assertAlmostEqual((covariance_loss(a,x)[0]-covariance_loss(a,y)[0])/2e-6,gb[i],places=6)
if __name__=='__main__':unittest.main()
