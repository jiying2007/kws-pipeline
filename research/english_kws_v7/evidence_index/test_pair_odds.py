import unittest
import numpy as np
from pair_odds import correct_pair
class PairOddsTests(unittest.TestCase):
    def test_invariant(self):
        p=np.log([[.1,.3,.2,.4],[.4,.2,.3,.1]])
        s=np.array([1.,-2.]);q=correct_pair(p,s,1,2)
        np.testing.assert_array_equal(q[:,[0,3]],p[:,[0,3]])
        np.testing.assert_allclose(np.exp(q[:,1:3]).sum(1),np.exp(p[:,1:3]).sum(1),atol=1e-12)
        np.testing.assert_allclose(q[:,1]-q[:,2],p[:,1]-p[:,2]+s,atol=1e-12)
        q=correct_pair(p,s,1,2,'replace');np.testing.assert_allclose(q[:,1]-q[:,2],s,atol=1e-12)
    def test_invalid(self):
        p=np.zeros((2,3))
        with self.assertRaises(ValueError):correct_pair(p,np.zeros(2),0,1)
        with self.assertRaises(ValueError):correct_pair(p,np.zeros(1),1,2)
