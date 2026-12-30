import ctypes as C,itertools,unittest,os,sys
from pathlib import Path
import numpy as np
from ctc_any_completion import AnyCompletion,hybrid
P=Path(__file__).resolve().parent;K=AnyCompletion(os.environ.get('ANY_LIB',str(P/'libany.so')))
def oracle(p,b,M,last,G):
    p=np.asarray(p,float);p=p/p.sum(1,keepdims=True);out=0.
    for a in itertools.product(range(p.shape[1]),repeat=len(p)):
        e=[t for t,c in enumerate(a)if c!=b and(t==0 or c!=a[t-1])]
        if any(z[-1]>=len(a)-last and all(t-s-1<=G for s,t in zip(z,z[1:]))for z in (e[i:i+M]for i in range(len(e)-M+1))):
            out+=np.prod([p[t,c]for t,c in enumerate(a)])
    return out
class Test(unittest.TestCase):
    def test_exhaustive(self):
        rng=np.random.default_rng(73)
        for C in (3,4):
            for b in (0,C-1):
                p=rng.random((6,C),dtype=np.float32)
                for M,last,G in itertools.product((1,2,3,6),(1,3,6),(0,1,3,6)):
                    self.assertAlmostEqual(K.mass(p,b,M,last,G),oracle(p,b,M,last,G),places=12)
    def test_deterministic(self):
        for seq,M,last,G,want in [([1,1,1],2,3,5,0),([1,0,1],2,3,1,1),([1,0,0,1],2,4,1,0),([1,2,1,2],3,1,0,1),([1,2,2,2],2,1,9,0),([0]*5,1,5,4,0)]:
            self.assertEqual(K.mass(np.eye(3,dtype=np.float32)[seq],0,M,last,G),want)
    def test_hybrid(self):
        a=np.array([[.90,.09,.01],[.02,.1,.88]],np.float32);b=np.array([[.2,.24,.56],[.5,.45,.05]],np.float32);x=hybrid(a,b,0)
        np.testing.assert_allclose(x[:,0],a[:,0],atol=1e-7);np.testing.assert_allclose(x[:,1:]/x[:,1:].sum(1,keepdims=True),b[:,1:]/b[:,1:].sum(1,keepdims=True),atol=1e-7);np.testing.assert_allclose(x.sum(1),1,atol=1e-7)
        np.testing.assert_allclose(hybrid(a,a,0),a,atol=1e-7)
        with self.assertRaises(ValueError):hybrid(a,np.array([[1,0,0],[1,0,0]]),0)
    def test_invalid(self):
        p=np.ones((2,3),np.float32)
        for b,M,last,G in [(-1,2,2,1),(0,0,2,1),(0,2,3,1),(0,2,2,-1),(0,2,2,129)]:
            with self.assertRaises(ValueError):K.mass(p,b,M,last,G)
        p[1]=0
        with self.assertRaises(ValueError):K.mass(p,0,2,2,1)
    def test_query_subset_and_buffer(self):
        rng=np.random.default_rng(11);p=rng.random((5,4),dtype=np.float32);z=p.astype(float);z/=z.sum(1,keepdims=True);b=3
        for q in ([0],[1,1],[0,1,2]):
            for G,last in itertools.product((0,1,4),(1,3,5)):
                mass=0.
                for a in itertools.product(range(4),repeat=len(z)):
                    e=[(t,c)for t,c in enumerate(a)if c!=b and(t==0 or c!=a[t-1])]
                    if any([c for _,c in w]==q and w[-1][0]>=len(z)-last and all(t-s-1<=G for (s,_),(t,_)in zip(w,w[1:]))for w in (e[i:i+len(q)]for i in range(len(e)-len(q)+1))):
                        mass+=np.prod([z[t,c]for t,c in enumerate(a)])
                self.assertLessEqual(mass,K.mass(p,b,len(q),last,G)+1e-12)
        n=K.lib.kws_any_scratch_bytes(4,3,4);buf=np.empty(n//8+1,np.float64);v=C.c_double(-99)
        args=(p.ctypes.data,len(p),4,b,3,5,4)
        for ptr,nb in [(buf.ctypes.data,n-1),(buf.ctypes.data+1,n),(0,n)]:
            self.assertNotEqual(K.f(*args,ptr,nb,C.byref(v)),0);self.assertEqual(v.value,-99)
if __name__=='__main__':unittest.main()
