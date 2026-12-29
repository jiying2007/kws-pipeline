import itertools, unittest, numpy as np
from ctc_conditioned_occupancy import *
def collapse(x):return tuple(k for i,k in enumerate(x)if k and(i==0 or x[i-1]!=k))
def brute(p,y,opened):
    n,c=p.shape;g=np.zeros_like(p);z=0.;e=np.zeros(len(y)+1)
    for x in itertools.product(range(c),repeat=n):
        s=collapse(x)
        if (s==y[:len(s)] if opened else s==y):
            a=np.prod(p[np.arange(n),x]);g[np.arange(n),x]+=a;z+=a;e[len(s)]+=a
    return (g/z,z,e/z) if z else (None,0,None)
class ConditionedOccupancyTests(unittest.TestCase):
    def test_enum(self):
        rng=np.random.default_rng(3)
        for n in range(1,6):
            p=rng.uniform(.02,1,(n,3));p/=p.sum(1,keepdims=True)
            for y in ((1,),(1,1),(1,2),(2,1,2)):
                for opened in (False,True):
                    g,l,e=conditioned_occupancy(np.log(p),y,open_prefix=opened);b,z,k=brute(p,y,opened)
                    if b is None:self.assertIsNone(g);self.assertTrue(np.isneginf(l))
                    else:np.testing.assert_allclose(g,b,atol=1e-12);np.testing.assert_allclose(np.exp(l),z,atol=1e-12);np.testing.assert_allclose(e,k,atol=1e-12)
    def test_prefix_not_full(self):
        p=np.array([[.01,.98,.01],[.98,.01,.01]])
        g,l,e=conditioned_occupancy(np.log(p),[1,2,2],open_prefix=True)
        self.assertGreater(e[1],.95);self.assertEqual(e[3],0);self.assertGreater(np.exp(l),.95)
    def test_mix_reject(self):
        p=np.array([[.98,.01,.01],[.98,.01,.01]])
        q,m,w,_=confidence_mix(np.log(p),[1,2],floor=.01,saturation=.1)
        self.assertEqual(w,0);np.testing.assert_allclose(q,p)
    def test_gradient(self):
        lp=np.log(np.array([[.6,.3,.1],[.3,.5,.2],[.4,.2,.4]]));g,_,_=conditioned_occupancy(lp,[1,2])
        eps=1e-6
        for i,k in itertools.product(range(3),repeat=2):
            a=lp.copy();b=lp.copy();a[i,k]+=eps;b[i,k]-=eps
            a-=np.logaddexp.reduce(a,axis=1,keepdims=True);b-=np.logaddexp.reduce(b,axis=1,keepdims=True)
            da=conditioned_occupancy(a,[1,2])[1];db=conditioned_occupancy(b,[1,2])[1]
            self.assertAlmostEqual((da-db)/(2*eps),g[i,k]-np.exp(lp[i,k]),places=7)
    def test_validation(self):
        with self.assertRaises(ValueError):conditioned_occupancy(np.zeros((2,3)),[1])
        with self.assertRaises(ValueError):conditioned_occupancy(np.log(np.full((2,3),1/3)),[0])
if __name__=='__main__':unittest.main()
