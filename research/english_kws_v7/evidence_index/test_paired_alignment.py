import unittest
import numpy as np
from paired_alignment import monotone_path,proportional_path,balanced_weights
from paired_dtw_retrieval import cosine_dtw
class TestAlignment(unittest.TestCase):
    def test_known(self):
        a=np.eye(3);b=a[[0,0,1,2]]
        p=monotone_path(a,b)
        np.testing.assert_array_equal(p,[[0,0],[0,1],[1,2],[2,3]])
        self.assertAlmostEqual(balanced_weights(p,3,4).sum(),1)
        self.assertEqual(cosine_dtw(a,b),0)
    def test_single(self):
        for n,m in [(1,1),(1,5),(5,1),(3,5),(9,2)]:
            p=proportional_path(n,m)
            self.assertAlmostEqual(balanced_weights(p,n,m).sum(),1)
    def test_invalid(self):
        for p in [[[0,0],[2,1]],[[0,0],[0,0],[1,1]],[[0,0],[1,0]]]:
            with self.assertRaises(ValueError): balanced_weights(p,2,2)
        with self.assertRaises(ValueError): monotone_path([[0,0]],[[1,0]])
    def test_dtw_cost(self):
        rng=np.random.default_rng(1)
        for n,m in [(3,8),(1,3),(8,4),(9,9)]:
            a=rng.normal(size=(n,5));b=rng.normal(size=(m,5));p=monotone_path(a,b)
            A=a[p[:,0]];B=b[p[:,1]]
            cost=np.mean(1-(A*B).sum(1)/np.linalg.norm(A,axis=1)/np.linalg.norm(B,axis=1))
            self.assertAlmostEqual(cost,cosine_dtw(a,b))
if __name__=='__main__':unittest.main()
