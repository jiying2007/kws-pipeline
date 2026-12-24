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
    def test_identical_frame_odds_can_flip_ctc(self):
        # Same-manner A and B have identical factors. Exact two-frame CTC
        # sequence score also depends on other frames and blank transitions.
        f=np.log([[.1,.6,.1,.2],[.1,.1,.5,.3]])
        factors=np.log([[1.,1.,1.,4.],[1.,1.,1.,1.]])
        z=fuse_group_factors(f,factors,[0,1,1,1],weight=1.)
        np.testing.assert_allclose(z[:,1]-z[:,2],f[:,1]-f[:,2],atol=1e-12)
        def single(q,k):
            a=np.exp(q)
            return a[0,k]*a[1,k]+a[0,0]*a[1,k]+a[0,k]*a[1,0]
        self.assertGreater(single(f,1),single(f,2))
        self.assertLess(single(z,1),single(z,2))
    def test_invalid(self):
        with self.assertRaises(ValueError):fuse_group_factors(np.zeros((1,2)),np.zeros((1,3)),[0,1])
