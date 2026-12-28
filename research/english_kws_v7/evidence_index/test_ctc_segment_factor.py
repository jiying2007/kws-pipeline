import unittest,itertools,numpy as np
from ctc_segment_factor import zero_one_scores,log_normalize,factorized_fusion
class SegmentFactorTest(unittest.TestCase):
    def test_dp_brute(self):
        x=np.log(np.array([[.5,.3,.2],[.3,.4,.3],[.2,.2,.6]]))
        s=zero_one_scores(x,3)
        for end in range(1,4):
            for d in range(1,end+1):
                mass=np.zeros(3);z=x[end-d:end]
                for path in itertools.product(range(3),repeat=d):
                    y=[c for i,c in enumerate(path) if c and (i==0 or c!=path[i-1])]
                    if len(y)<=1:mass[y[0] if y else 0]+=np.exp(sum(z[i,c] for i,c in enumerate(path)))
                np.testing.assert_allclose(np.exp(s[end-1,d-1]),mass,atol=1e-12)
    def test_fusion_invariant(self):
        r=np.random.default_rng(4);a=r.normal(size=(6,3,4));b=r.normal(size=(6,3,4))
        p=log_normalize(a)
        for w in (0.,.5,1.):
            q=factorized_fusion(a,b,w)
            np.testing.assert_allclose(q[...,0],p[...,0],atol=1e-12);np.testing.assert_allclose(np.exp(q).sum(-1),1.,atol=1e-12)
        np.testing.assert_allclose(factorized_fusion(a,b,0),p,atol=1e-12)
        with self.assertRaises(ValueError):factorized_fusion(a,b,1.2)
    def test_single_nonblank(self):
        a=np.log(np.array([[.3,.7]]));b=np.log(np.array([[.8,.2]]))
        np.testing.assert_allclose(factorized_fusion(a,b,1.),a)
if __name__=='__main__':unittest.main()
