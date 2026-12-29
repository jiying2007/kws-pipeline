import unittest,itertools
import numpy as np
from state_balanced_query import hard_path,core_softmin
class TestStateBalancedQuery(unittest.TestCase):
    def test_exact_viterbi(self):
        rng=np.random.default_rng(635);x=rng.normal(size=(7,4));p,v=hard_path(x)
        candidates=[]
        for cuts in itertools.combinations(range(1,7),3):
            z=np.repeat(np.arange(4),np.diff([0,*cuts,7]));candidates.append(x[np.arange(7),z].sum())
        self.assertAlmostEqual(v,max(candidates));self.assertEqual(len(set(p)),4)
    def test_gradient_and_boundary_coverage(self):
        x=np.array([[8,0,0,0],[0,8,0,0],[0,8,0,0],[0,0,2,0],[0,0,0,8]],float)
        v,g,p=core_softmin(x);self.assertEqual(p.tolist(),[0,1,1,2,3]);self.assertAlmostEqual(g.sum(),1)
        self.assertEqual(g[:,0].sum(),0);self.assertEqual(g[:,3].sum(),0)
        self.assertGreater(g[:,2].sum(),g[:,1].sum())
        for i,j in ((1,1),(3,2),(0,0)):
            d=np.zeros_like(x);d[i,j]=1e-5
            n=(core_softmin(x+d)[0]-core_softmin(x-d)[0])/2e-5
            self.assertAlmostEqual(n,g[i,j],places=6)
    def test_invalid(self):
        with self.assertRaises(ValueError):hard_path(np.ones((2,3)))
        with self.assertRaises(ValueError):core_softmin(np.ones((3,2)))
if __name__=='__main__':unittest.main()
