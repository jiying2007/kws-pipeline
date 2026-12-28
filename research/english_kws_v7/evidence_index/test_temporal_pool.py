import unittest
import numpy as np
from temporal_pool import *
class TemporalPoolTests(unittest.TestCase):
    def test_bins_and_gradient(self):
        x=np.arange(21.).reshape(7,3);v,k=pool_bins(x);g=np.arange(12.);d=pool_backward(g,k,3)
        for idx in [(0,0),(3,1),(6,2)]:
            a=x.copy();b=x.copy();a[idx]+=1e-5;b[idx]-=1e-5
            self.assertAlmostEqual(d[idx],(pool_bins(a)[0]@g-pool_bins(b)[0]@g)/2e-5,places=6)
    def test_interval_parity(self):
        r=np.random.default_rng(7);h=r.normal(size=(25,6));W=r.normal(size=(24,4));b=r.normal(size=4);Q=r.normal(size=(2,4))
        z=temporal_interval_distance(h,W,b,Q)
        for t in range(len(h)):
            for a in range(4,t+1):
                e=pool_bins(h[t-a:t+1])[0]@W+b;e/=np.linalg.norm(e)
                np.testing.assert_allclose(z[t,a],1-(Q/np.linalg.norm(Q,axis=1,keepdims=True))@e,atol=1e-12)
        np.testing.assert_allclose(z[:17,:17],temporal_interval_distance(h[:17],W,b,Q))
    def test_order_not_mean(self):
        h=np.eye(4);a,_=pool_bins(h);b,_=pool_bins(h[::-1]);self.assertFalse(np.array_equal(a,b));np.testing.assert_equal(h.mean(0),h[::-1].mean(0))
if __name__=='__main__':unittest.main()
