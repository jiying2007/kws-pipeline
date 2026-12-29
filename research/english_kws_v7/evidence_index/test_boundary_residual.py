import unittest
import numpy as np
from boundary_residual import endpoint_features,fit_offset,correct,witness_stages
class BoundaryResidualTests(unittest.TestCase):
    def test_endpoint_features_prefix(self):
        h=np.arange(12.).reshape(6,2)
        x=endpoint_features(h,4,'joint')
        np.testing.assert_equal(x[5,3],np.r_[h[2],h[5],1])
        np.testing.assert_equal(x[:4],endpoint_features(h[:4],4,'joint'))
    def test_zero_and_rank(self):
        h=np.arange(8.).reshape(4,2);z=np.arange(24.).reshape(4,3,2);z[0,1:]=-np.inf
        np.testing.assert_array_equal(correct(z,h,np.zeros(5),'joint'),z)
        q=correct(z,h,np.arange(5.),'joint')
        np.testing.assert_array_equal(q[:,:,0]>q[:,:,1],z[:,:,0]>z[:,:,1])
        np.testing.assert_array_equal(np.isfinite(q),np.isfinite(z))
    def test_fit_offset(self):
        x=np.array([[-1.,1.],[-2.,1.],[1.,1.],[2.,1.]])
        b,c=fit_offset(x,np.zeros(4),[0,0,1,1],np.ones(4))
        self.assertTrue(all(a>=b for a,b in zip(c,c[1:])))
        np.testing.assert_array_equal(x@b>0,[False,False,True,True])
    def test_invalid(self):
        with self.assertRaises(ValueError):fit_offset(np.ones((2,1)),[0,0],[0,2],[1,1])
        with self.assertRaises(ValueError):endpoint_features(np.zeros((2,2)),3,'future')
    def test_nested_witness(self):
        z=np.array([[[-1.,-2.],[2.,3.]]])
        self.assertEqual(witness_stages(z,[[True,True]],0),(True,True,False))
        self.assertEqual(witness_stages(z,[[False,False]],0),(False,False,False))
        self.assertEqual(witness_stages(z,[[False,True]],1),(True,True,True))
        self.assertEqual(witness_stages(np.array([[[1.,1.]]]),[[True]],0),(True,False,False))
if __name__=='__main__':unittest.main()
