import unittest
import numpy as np
from group_factor_fusion import fuse_group_factors
class GroupTests(unittest.TestCase):
    def test_mass(self):
        f=np.log([[.1,.2,.3,.1,.3],[.3,.1,.2,.2,.2]])
        y=np.log([[1,.9,.1,.1,.9],[1,.1,.9,.9,.1]])
        z=fuse_group_factors(f,y,[0,1,1,2,2])
        np.testing.assert_array_equal(z[:,0],f[:,0])
        for a in [[1,2],[3,4]]:np.testing.assert_allclose(np.exp(z[:,a]).sum(1),np.exp(f[:,a]).sum(1),atol=1e-12)
        self.assertGreater(z[0,1],f[0,1]);self.assertGreater(z[0,4],f[0,4])
    def test_noop(self):
        x=np.zeros((2,3));np.testing.assert_array_equal(fuse_group_factors(x,x,[0,1,2]),x)
        np.testing.assert_array_equal(fuse_group_factors(x,x,[0,1,1],0),x)
    def test_invalid(self):
        with self.assertRaises(ValueError):fuse_group_factors(np.zeros((1,2)),np.zeros((1,3)),[0,1])
