import unittest,itertools
import numpy as np
from numpy_native_trainability import logsoftmax
from candidate_sequence_distill import candidate_support,candidate_distribution,candidate_kl,absolute_candidate_kl
class TestCandidateSequenceDistill(unittest.TestCase):
    def test_gradient_and_union(self):
        z=np.random.default_rng(8).normal(size=(5,5));paths=[[[1,2],[1,3]],[[2,2]],[[3,1]],[[4]]];q=np.array([.42,.11,.07,.4])
        for temp in (1.,3.):
            p=logsoftmax(z);l,g,s,pred=candidate_kl(p,paths,q,temp)
            exact=np.zeros(4)
            for raw in itertools.product(range(5),repeat=5):
                y=tuple(k for t,k in enumerate(raw)if k and (not t or k!=raw[t-1]))
                for i,ys in enumerate(paths):
                    if y in list(map(tuple,ys)):exact[i]+=np.exp(sum(p[t,k]for t,k in enumerate(raw)))
            np.testing.assert_allclose(np.exp(s),exact,atol=1e-12,rtol=0)
            for (t,k) in ((0,0),(2,2),(4,4)):
                a=z.copy();b=z.copy();a[t,k]+=1e-5;b[t,k]-=1e-5
                delta=(candidate_kl(logsoftmax(a),paths,q,temp)[0]-candidate_kl(logsoftmax(b),paths,q,temp)[0])/2e-5
                self.assertAlmostEqual(g[t,k],delta,places=7)
    def test_absolute_with_complement(self):
        z=np.random.default_rng(18).normal(size=(5,4));paths=[[[1,2],[2,1]],[[3]],[[1,1]]];q=np.array([.2,.1,.05,.65])
        p=logsoftmax(z);l,g,lp,pred=absolute_candidate_kl(p,paths,q)
        self.assertAlmostEqual(pred.sum(),1,places=12)
        self.assertAlmostEqual(pred[-1],1-pred[:-1].sum(),places=12)
        for t,k in ((0,0),(3,1),(4,3)):
            a=z.copy();b=z.copy();a[t,k]+=1e-5;b[t,k]-=1e-5
            d=(absolute_candidate_kl(logsoftmax(a),paths,q)[0]-absolute_candidate_kl(logsoftmax(b),paths,q)[0])/2e-5
            self.assertAlmostEqual(g[t,k],d,places=7)
    def test_support_and_invalid(self):
        p=logsoftmax(np.ones((2,4)));paths=[[[1]],[[2,2]],[[3]]]
        lp,s,g,mask=candidate_distribution(p,paths);np.testing.assert_array_equal(mask,[True,False,True])
        self.assertTrue(np.isneginf(lp[1]));self.assertEqual(candidate_kl(p,paths,[.5,0,.5])[2][1],-np.inf)
        with self.assertRaises(ValueError):candidate_kl(p,paths,[.4,.2,.4])
        with self.assertRaises(ValueError):candidate_support([[[1,2]],[[1,2]]],3,4)
        with self.assertRaises(ValueError):candidate_distribution(p,[[[1,1]],[[2]]])
if __name__=='__main__':unittest.main()
