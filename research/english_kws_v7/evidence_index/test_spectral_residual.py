import unittest
import numpy as np
from spectral_residual import augment,warm_expand
class SpectralResidualTests(unittest.TestCase):
 def test_preserve_and_reconstruct(self):
  rng=np.random.default_rng(9);m=rng.normal(size=(7,80));old=rng.normal(size=(3,160));s=np.linspace(1,2,80);x=augment(m,old,s);np.testing.assert_equal(x[:,:160],old)
  r=x[:,160:]*s;p=m[:6].reshape(3,2,40,2);mean=p.mean(-1);np.testing.assert_allclose(mean-r.reshape(3,2,40),p[:,:,:,0]);np.testing.assert_allclose(mean+r.reshape(3,2,40),p[:,:,:,1]);w=rng.normal(size=(3,160,3));v=warm_expand(w);np.testing.assert_equal(v[:,:160,:],w);np.testing.assert_equal(v[:,160:,:],0)
 def test_prefix(self):
  rng=np.random.default_rng(0);m=rng.normal(size=(12,80));a=rng.normal(size=(6,160));s=np.ones(80);np.testing.assert_equal(augment(m[:7],a[:3],s),augment(m,a,s)[:3])
if __name__=='__main__':unittest.main()
