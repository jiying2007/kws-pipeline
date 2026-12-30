import ctypes as C,itertools,os,unittest
from pathlib import Path
import numpy as np
from ctc_gap import Gap
P=Path(__file__).resolve().parent
g=Gap(os.environ.get('KWS_GAP_LIB',str(P/'libgap.so')))
def oracle(p,q,blank,last,G,mode):
    p=np.asarray(p,np.float64);p=p/p.sum(1,keepdims=True);out=0.
    for a in itertools.product(range(p.shape[1]),repeat=len(p)):
        e=[(t,c)for t,c in enumerate(a)if c!=blank and (t==0 or c!=a[t-1])]
        for i in range(len(e)-len(q)+1):
            b=e[i:i+len(q)]
            if [c for _,c in b]!=list(q) or b[-1][0]<len(p)-last:continue
            if mode:
                good=all(t-s-1<=G for (s,_),(t,_)in zip(b,b[1:]))
            else:
                good=all(max((len(list(z))for k,z in itertools.groupby(a[s+1:t])if k==blank),default=0)<=G for (s,_),(t,_)in zip(b,b[1:]))
            if good:
                out+=np.prod([p[t,c]for t,c in enumerate(a)]);break
    return out
class Test(unittest.TestCase):
    def test_random_exhaustive(self):
        rng=np.random.default_rng(623)
        for n in (3,4):
            for b in (0,n-1):
                z=[i for i in range(n)if i!=b];a,c=z[:2]
                for q in ([a],[a,c],[a,a],[a,c,a],[a,a,c]):
                    p=rng.random((6,n),dtype=np.float32)
                    for last in (1,3,6):
                        for mode in (0,1):
                            prev=-1
                            for G in (0,1,3,6):
                                v=g.mass(p,q,b,last,G,mode);self.assertAlmostEqual(v,oracle(p,q,b,last,G,mode),places=12);self.assertGreaterEqual(v+1e-13,prev);prev=v
    def test_deterministic(self):
        for seq,q,G,mode,want in [([1,0,2],[1,2],1,1,1),([1,0,0,2],[1,2],1,1,0),([1,1,1,2],[1,2],1,1,0),([1,1,1,2],[1,2],1,0,1),([1,0,1],[1,1],1,1,1),([1,1,1],[1,1],2,1,0),([1,0,0,2,1,2],[1,2],1,1,1),([1,2,1,2,1],[1,2,1],0,1,1)]:
            self.assertEqual(g.mass(np.eye(3,dtype=np.float32)[seq],q,0,len(seq),G,mode),want)
        p=np.eye(3,dtype=np.float32)[[1,2,2,2]]
        self.assertEqual(g.mass(p,[1,2],0,2,5,1),0)
        self.assertEqual(g.mass(p,[1,2],0,4,5,1),1)
    def test_bad_input(self):
        p=np.ones((3,3),np.float32)
        for q in ([],[0],[9],[-1]):
            with self.assertRaises(ValueError):g.mass(p,q,0,3,2,0)
        p[0,0]=np.nan
        with self.assertRaises(ValueError):g.mass(p,[1],0,3,2,0)
    def test_native_buffer_contract(self):
        p=np.eye(3,dtype=np.float32)[[1,2]*16];q=np.array([1,2]*16,np.uint16)
        n=g.lib.kws_gap_scratch_bytes(32,128);buf=np.empty(n//8+1,np.float64);v=C.c_double(-99)
        args=[p.ctypes.data,len(p),3,0,q.ctypes.data,len(q),len(p),128,1]
        self.assertEqual(g.f(*args,buf.ctypes.data,n,C.byref(v)),0);self.assertEqual(v.value,1.)
        for ptr,size in [(buf.ctypes.data,n-1),(buf.ctypes.data+1,n),(0,n)]:
            v.value=-99;self.assertNotEqual(g.f(*args,ptr,size,C.byref(v)),0);self.assertEqual(v.value,-99)
        for i,x in [(6,len(p)+1),(8,3),(7,129)]:
            bad=list(args);bad[i]=x;self.assertNotEqual(g.f(*bad,buf.ctypes.data,n,C.byref(v)),0)
        for val in (0.,-1.,float('inf'),float('nan')):
            p[0]=val;self.assertNotEqual(g.f(*args,buf.ctypes.data,n,C.byref(v)),0)
        self.assertEqual(g.lib.kws_gap_scratch_bytes(33,128),0)
if __name__=='__main__':unittest.main()
