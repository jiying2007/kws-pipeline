import unittest
import numpy as np
from candidate_grid_fit import standardize,apply_grid,fit_grid,rising_events
class TestCandidateGridFit(unittest.TestCase):
    def test_same_normalizer_mask(self):
        x=np.array([[1,0,1,1,1],[1,0,1,1,-1],[1,0,1,1,2],[1,0,1,1,-2]],float);y=np.array([1,0,1,0])
        mu,sd=standardize(x)
        a=apply_grid(x,mu,sd,False);b=apply_grid(x,mu,sd,True)
        np.testing.assert_array_equal(a[:,:4],b[:,:4]);self.assertTrue(np.all(a[:,4]==0))
        w=fit_grid(a,y);v=fit_grid(b,y)
        self.assertEqual(w[4],0);self.assertGreater(v[4],0);self.assertTrue(np.array_equal((b@v>0).astype(int),y))
    def test_rise(self):
        np.testing.assert_array_equal(rising_events([-1,1,1,0,1]),[1,4])
        self.assertEqual(len(rising_events([])),0)
    def test_invalid(self):
        with self.assertRaises(ValueError):fit_grid(np.ones((3,5)),[1,1,1])
        with self.assertRaises(ValueError):apply_grid(np.ones((1,5)),np.zeros(5),np.zeros(5),True)
