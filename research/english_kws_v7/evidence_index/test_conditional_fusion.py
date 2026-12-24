import unittest
import numpy as np
from conditional_fusion import fuse_nonblank
class FusionTests(unittest.TestCase):
    def test_mass_and_unmatched(self):
        f=np.log([[.4,.3,.3],[.2,.5,.3],[.9,.05,.05]])
        c=np.log([[.1,.8,.1],[.1,.1,.8]])
        z=fuse_nonblank(f,c,[0,1,2],np.array([0,1,-1]))
        np.testing.assert_array_equal(z[:,0],f[:,0]);np.testing.assert_array_equal(z[2],f[2])
        np.testing.assert_allclose(np.exp(z).sum(1),np.exp(f).sum(1),atol=1e-12)
        self.assertGreater(z[0,1],z[0,2])
        np.testing.assert_array_equal(fuse_nonblank(f,c,[0,1,2],np.array([0,1,-1]),0),f)
    def test_same_manner_ratio(self):
        f=np.log([[.1,.3,.2,.4]]);c=np.log([[.1,.8,.1]])
        z=fuse_nonblank(f,c,[0,1,1,2],np.array([0]));self.assertAlmostEqual(z[0,1]-z[0,2],f[0,1]-f[0,2])
    def test_invalid(self):
        f=np.zeros((1,3));c=np.zeros((1,3))
        with self.assertRaises(ValueError):fuse_nonblank(f,c,[0,0,2],np.array([0]))
        with self.assertRaises(ValueError):fuse_nonblank(f,c,[0,1,2],np.array([2]))
