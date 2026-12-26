import itertools
import math
import unittest
import numpy as np
from observer_claim_contract import Observation, admit_claim, admit_complete
from ctc_nonphone_marginal import marginalize

def row(family, positive=1., counter=-1., qualified=True, p=((1,),), n=((2,),)):
    return Observation(family,qualified,p,n,positive,counter)

class ObserverTests(unittest.TestCase):
    def test_independent_and_absolute(self):
        self.assertFalse(admit_claim([row("A"),row("A")]))
        self.assertTrue(admit_claim([row("A"),row("B")]))
        self.assertFalse(admit_claim([row("A"),row("B",counter=.1)]))
        self.assertFalse(admit_claim([row("A"),row("B",p=((1,),),n=((1,),))]))
        self.assertFalse(admit_claim([row("A"),row("B",qualified=False)]))
        self.assertFalse(admit_claim([row("A"),row("B",positive=float("nan"))]))
        self.assertFalse(admit_claim([row("A"),row("B"),row("B",counter=0.)]))
    def test_separate_complete_gate(self):
        rows=[row("A"),row("B")]
        self.assertFalse(admit_complete({"x":rows},["x","y"],True))
        self.assertFalse(admit_complete({"x":rows},["x"],False))
        self.assertTrue(admit_complete({"x":rows},["x"],True))
    def test_exact_marginal(self):
        probabilities=np.array([[.21,.31,.18,.20,.10],[.2,.3,.1,.2,.2],[.1,.2,.3,.1,.3]])
        def collapse(path):
            result=[]
            for prev, p in zip([-1]+list(path),path):
                if p!=prev and p!=0:
                    result.append(p)
            return tuple(result)
        def all_mass(p, erase):
            out={}
            for path in itertools.product(range(5),repeat=3):
                y=collapse([0 if k in erase else k for k in path])
                out[y]=out.get(y,0.)+math.prod(p[i,k] for i,k in enumerate(path))
            return out
        expected=all_mass(probabilities,{3,4})
        result=all_mass(np.exp(marginalize(np.log(probabilities),0,[3,4])),set())
        for y,mass in expected.items(): self.assertAlmostEqual(result[y],mass,places=14)
        self.assertAlmostEqual(result[(1,1)],expected[(1,1)],places=14)
        self.assertGreater(result[(2,)],0) # not a blank or silently erased unknown
    def test_bad_ids(self):
        x=np.zeros((2,4))
        for ids in ([0],[2,2],[4],[-1]):
            with self.assertRaises(ValueError): marginalize(x,0,ids)
if __name__=='__main__': unittest.main()
