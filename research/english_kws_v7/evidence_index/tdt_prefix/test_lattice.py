import itertools, unittest
import numpy as np
from lattice import exact_mass,token_path

def brute(a,b,y,blank,D,alt):
    T,U,_=a.shape
    def go(t,u):
        if t==T:return float(u==U-1)
        out=0.
        for k,d in enumerate(D):
            end=t+d
            if end>T:continue
            if d and (end<T or u==U-1):out+=a[t,u,blank]*b[t,u,k]*go(end,u)
            if u<U-1 and (end<T or alt and u==U-2):out+=a[t,u,y[u]]*b[t,u,k]*go(end,u+1)
        return out
    return go(0,0)
class Tests(unittest.TestCase):
    def test_terminal_reversal(self):
        a=np.array([[[.8,.2],[.1,.9]]]);b=np.array([[[.25,.75],[.2,.8]]])
        def run(alt):return np.exp(exact_mass(np.log(a),np.log(b),[0],1,[0,1],alt))
        empty=np.exp(exact_mass(np.log(a[:,:1]),np.log(b[:,:1]),[],1,[0,1]))
        self.assertAlmostEqual(empty,.15);self.assertAlmostEqual(run(False),.144);self.assertAlmostEqual(run(True),.744);self.assertLess(run(False),empty);self.assertGreater(run(True),empty)
    def test_brute_exhaustion(self):
        rng=np.random.default_rng(1330)
        for T,U,alt,rep in itertools.product(range(1,5),range(1,5),(False,True),range(25)):
            a=rng.dirichlet([1,1,1],size=(T,U));b=rng.dirichlet([1,1,1],size=(T,U));y=[i%2 for i in range(U-1)] if rep%2 else [0]*(U-1)
            v=np.exp(exact_mass(np.log(a),np.log(b),y,2,[0,1,2],alt));self.assertAlmostEqual(v,brute(a,b,y,2,[0,1,2],alt),places=12)
    def test_forbidden_blank_zero_and_overshoot(self):
        a=np.log(np.array([[[.1,.9]]]));b=np.log(np.array([[[.8,.1,.1]]]));self.assertAlmostEqual(np.exp(exact_mass(a,b,[],1,[0,1,2])),.09)
    def test_word_segmentation(self):
        tok={0:'<unk>',1:'▁a',2:'b',3:'▁ab',4:'<blk>'};self.assertEqual(token_path('ab',tok,4),(3,))
        with self.assertRaises(ValueError):token_path('xyz',tok,4)
if __name__=='__main__':unittest.main()
