import unittest
import numpy as np
from direction_net import spatial_inverse
class Tests(unittest.TestCase):
 def test_bypass(self):
  z=np.random.default_rng(8).normal(size=(8,2,161)).astype(np.float32).astype(np.complex64)
  y,g=spatial_inverse(z,np.zeros(8),np.zeros(8),np.ones(8))
  np.testing.assert_array_equal(y,z[:,0]);self.assertTrue(np.all(g==0))
 def test_regularized_inverse(self):
  rng=np.random.default_rng(9);z=(rng.normal(size=(4,2,161))+1j*rng.normal(size=(4,2,161))).astype(np.complex64);dt=np.array([1.5,-1.5,1,2]);di=np.array([-1.5,1.5,-1.5,-2]);y,g=spatial_inverse(z,dt,di,np.ones(4))
  w=2*np.pi*np.arange(161)/320
  for i in range(4):
   A=np.empty((161,2,2),complex);A[:,0,:]=1;A[:,1,0]=np.exp(-1j*w*dt[i]);A[:,1,1]=np.exp(-1j*w*di[i]);H=A.conj().transpose(0,2,1);q=np.linalg.solve(H@A+.05*np.eye(2)[None],H);v=np.einsum('fc,cf->f',q[:,0,:],z[i]);np.testing.assert_allclose(y[i],v,rtol=2e-6,atol=2e-6)
 def test_no_future_per_frame(self):
  rng=np.random.default_rng(10);a=(rng.normal(size=(8,2,161))+1j*rng.normal(size=(8,2,161))).astype(np.complex64);b=a.copy();b[4:]=0;dt=np.ones(8)*1.5;di=-dt;conf=np.ones(8);y,_=spatial_inverse(a,dt,di,conf);z,_=spatial_inverse(b,dt,di,conf);np.testing.assert_array_equal(y[:4],z[:4])
if __name__=='__main__':unittest.main()
