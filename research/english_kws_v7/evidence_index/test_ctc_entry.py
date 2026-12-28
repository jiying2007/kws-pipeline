import itertools, unittest
import numpy as np
from ctc_entry import first_entry

def exhaustive(prob,ref,pos):
    mass=np.zeros(len(prob))
    for path in itertools.product(range(prob.shape[1]),repeat=len(prob)):
        ev=[(k,i) for i,k in enumerate(path) if k!=0 and (i==0 or path[i-1]!=k)]
        if tuple(k for k,i in ev)==tuple(ref):
            mass[ev[pos][1]]+=np.prod([prob[i,k] for i,k in enumerate(path)])
    return mass
class EntryTests(unittest.TestCase):
    def test_exhaustive(self):
        rng=np.random.default_rng(169)
        for T in range(1,6):
            p=rng.random((T,3));p/=p.sum(1,keepdims=True)
            for r in [(1,),(1,1),(1,2),(2,1,2)]:
                for pos in range(len(r)):
                    ref=exhaustive(p,r,pos);mass,entry=first_entry(np.log(p),r,pos)
                    np.testing.assert_allclose(np.exp(entry),ref,rtol=1e-12,atol=1e-14)
                    self.assertAlmostEqual(np.exp(mass),ref.sum(),places=13)
    def test_blank_tail(self):
        x=np.log([[.1,.9],[.9,.1],[.99,.01]])
        for r in [(1,),(1,1)]:
            a,e=first_entry(x,r,len(r)-1)
            b,f=first_entry(np.vstack([x,[0.,-np.inf]]),r,len(r)-1)
            self.assertAlmostEqual(a,b);np.testing.assert_allclose(e,f[:-1]);self.assertTrue(np.isneginf(f[-1]))
    def test_toy_flip(self):
        x=np.log([[.1,.9],[.9,.1],[.99,.01]])
        a,_=first_entry(x,[1],0);b,_=first_entry(x,[1,1],1)
        self.assertGreater(a,b)
        a,_=first_entry(np.vstack([x,np.log([.1,.9])]),[1],0)
        b,e=first_entry(np.vstack([x,np.log([.1,.9])]),[1,1],1)
        self.assertGreater(b,a);self.assertAlmostEqual(np.exp(e[-1]),.81081)
    def test_invalid(self):
        for x,r,pos in [(np.zeros((2,2)),[0],0),(np.zeros((2,2)),[1],1),(np.full((2,2),np.nan),[1],0)]:
            with self.assertRaises(ValueError):first_entry(x,r,pos)
