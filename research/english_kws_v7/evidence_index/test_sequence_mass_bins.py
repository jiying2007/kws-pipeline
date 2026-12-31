import itertools, unittest
import numpy as np
from sequence_mass_bins import partition, ctc_logprob
def collapse(path):
    return tuple(x for i,x in enumerate(path) if x and (i==0 or x!=path[i-1]))
class Tests(unittest.TestCase):
    def test_exhaustive(self):
        for t in range(1,6):
            p=np.random.default_rng(t).uniform(.01,1,(t,3));p/=p.sum(1,keepdims=True)
            d={}
            for a in itertools.product(range(3),repeat=t):
                q=collapse(a);d[q]=d.get(q,0)+np.prod(p[np.arange(t),a])
            for ref in [(),(1,),(2,),(1,1),(1,2),(2,1),(2,2),(1,2,1)]:
                self.assertAlmostEqual(np.exp(ctc_logprob(np.log(p),ref)),d.get(ref,0),places=12)
                foil=(2,) if ref!=(2,) else (1,)
                b=partition(np.log(p),ref,foil)
                self.assertAlmostEqual(b['other'],1-d.get(ref,0)-d.get(foil,0),places=12)
    def test_ratio_not_mass(self):
        a=partition(np.log([[.1,.8,.1]]),(1,),(2,))
        b=partition(np.log([[.991,.008,.001]]),(1,),(2,))
        self.assertAlmostEqual(a['conditional'],b['conditional'])
        self.assertAlmostEqual(a['ref']/b['ref'],100)
    def test_validation(self):
        with self.assertRaises(ValueError): partition(np.log([[.1,.8,.1]]),(1,),(1,))
        with self.assertRaises(ValueError): ctc_logprob(np.array([[0.,np.nan]]),(1,))
if __name__=='__main__': unittest.main()
