import itertools,unittest
import numpy as np
from ctc_anchor import anchor_mass
class AnchorTests(unittest.TestCase):
    def test_exhaustive(self):
        rng=np.random.default_rng(189)
        for T in range(1,6):
            p=rng.random((T,3));p/=p.sum(1,keepdims=True);mask=np.arange(T)%2==1
            for ref in [(1,),(1,1),(1,2)]:
                for pos in range(len(ref)):
                    total=hit=0.
                    for path in itertools.product(range(3),repeat=T):
                        runs=[]
                        for j,k in enumerate(path):
                            if k and (not j or path[j-1]!=k):runs.append([k,[j]])
                            elif k:runs[-1][1].append(j)
                        if tuple(x[0] for x in runs)==ref:
                            a=np.prod([p[t,k] for t,k in enumerate(path)]);total+=a
                            if any(mask[t] for t in runs[pos][1]):hit+=a
                    x,y=anchor_mass(np.log(p),ref,pos,mask)
                    self.assertAlmostEqual(np.exp(x),total,places=12);self.assertAlmostEqual(np.exp(y),hit,places=12)
    def test_mask_controls(self):
        lp=np.log([[.1,.9],[.8,.2],[.1,.9]])
        a,b=anchor_mass(lp,[1,1],1,np.ones(3,bool));self.assertAlmostEqual(a,b)
        _,b=anchor_mass(lp,[1,1],1,np.zeros(3,bool));self.assertTrue(np.isneginf(b))
