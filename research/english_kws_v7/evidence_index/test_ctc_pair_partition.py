import itertools,unittest
import numpy as np
from ctc_pair_partition import partition
from ctc_occurrence import occurrence_probability
class PairPartitionTests(unittest.TestCase):
    def test_exhaustive(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(5,5));p=np.exp(x-x.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        for a,b in [([1],[2]),([1,2],[2,1]),([1,1],[1]),([1,2],[1,2]),([1,2,1],[2,1])]:
            expected=np.zeros(4)
            for path in itertools.product(range(5),repeat=5):
                s=[v for i,v in enumerate(path)if v and (i==0 or v!=path[i-1])]
                hit=lambda q:any(s[i:i+len(q)]==q for i in range(len(s)-len(q)+1))
                expected[int(hit(a))+2*int(hit(b))]+=np.prod(p[np.arange(5),path])
            got=partition(x,a,b);np.testing.assert_allclose(got,expected,atol=1e-13)
            np.testing.assert_allclose([got[1]+got[3],got[2]+got[3],sum(got[1:])],[occurrence_probability(x,[a]),occurrence_probability(x,[b]),occurrence_probability(x,[a,b])],atol=1e-12)
    def test_tiny_exclusive(self):
        x=np.array([[0.,-100.,-120.],[0.,-100.,-120.]])
        z=partition(x,[1],[2]);self.assertTrue(np.all(z>0))
        self.assertAlmostEqual(z.sum(),1.)
    def test_invalid(self):
        for x,a,b in [(np.zeros((0,3)),[1],[2]),(np.zeros((2,3)),[0],[2]),(np.zeros((2,3)),[1],[]),(np.zeros((2,3)),[1],[3]),(np.array([[0.,np.nan]]),[1],[1])]:
            with self.assertRaises(ValueError):partition(x,a,b)
if __name__=='__main__':unittest.main()
