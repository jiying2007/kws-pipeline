import unittest
import numpy as np
from query_cohort import flow_maxima,fit_scale,normalize,pair_winners
class QueryCohortTests(unittest.TestCase):
    def test_duplicate_ticks_not_independent(self):
        x=np.array([[2.,.2],[3.,.1],[1.,.7]]);k,m=flow_maxima(x,['a','a','b']);self.assertEqual(k,['a','b']);np.testing.assert_array_equal(m,[[3,.2],[1,.7]])
        b,n=fit_scale(m,1,1e-8,2);np.testing.assert_array_equal(b,[3,.7]);np.testing.assert_array_equal(n,[2,2])
    def test_missing_and_zero(self):
        _,a=flow_maxima([[0,0],[0,2]],['a','b'],[[True,False],[True,True]])
        b,n=fit_scale(a,1,1e-8,1);np.testing.assert_array_equal(b,[1e-8,2]);np.testing.assert_array_equal(normalize([0,2],b),[0,1])
        with self.assertRaises(ValueError):fit_scale(a,1,1e-8,2)
    def test_post_normalization_competition(self):
        a=normalize([.1,.2],[.01,1]);np.testing.assert_allclose(pair_winners(a),[10,0]);np.testing.assert_array_equal(pair_winners([1,1]),[0,0])
    def test_invalid(self):
        with self.assertRaises(ValueError):normalize([1,2],[0,1])
        with self.assertRaises(ValueError):flow_maxima([[-1]],['a'])
    def test_guarded_near_tie(self):
        from query_cohort import guarded_pair_winners
        np.testing.assert_array_equal(guarded_pair_winners([1,1.0000001,2,1]),[0,0,2,0])
    def test_shrink(self):
        from query_cohort import geometric_shrink
        np.testing.assert_allclose(geometric_shrink([[1,4,9],[1,2,8]]),[2,4,6])
        with self.assertRaises(ValueError):geometric_shrink([[float('nan'),1]])
