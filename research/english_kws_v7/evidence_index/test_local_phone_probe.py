import unittest,numpy as np
from local_phone_probe import fit_pair_ridge,pair_ridge_score
class TestLocalPhoneProbe(unittest.TestCase):
    def test_train_only_normalization_and_constant_dimension(self):
        x=np.array([[-2.,4.],[-1.,4.],[1.,4.],[2.,4.]])
        y=np.array([-1.,-1.,1.,1.]);mu,sd,w,b=fit_pair_ridge(x,y)
        np.testing.assert_array_equal(mu,[0,4])
        self.assertGreater(sd[1],0);self.assertEqual(w[1],0)
        held=np.array([[-3.,99.],[3.,-99.]])
        np.testing.assert_array_equal(np.sign(pair_ridge_score(held,mu,sd,w,b)),[-1,1])
        np.testing.assert_array_equal(mu,[0,4])
    def test_invalid_fit(self):
        self.assertRaises(ValueError,fit_pair_ridge,np.zeros((2,2)),[-1,-1])
        self.assertRaises(ValueError,fit_pair_ridge,np.zeros((2,2)),[-1,1],0)
        self.assertRaises(ValueError,pair_ridge_score,[1],[0],[0],[1],0)
