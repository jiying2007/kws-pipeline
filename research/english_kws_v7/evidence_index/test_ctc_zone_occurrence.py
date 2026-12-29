import itertools,unittest
import numpy as np
from ctc_occurrence import occurrence_probability
from ctc_zone_occurrence import zone_occurrence

class CTCZoneOccurrenceTests(unittest.TestCase):
    def test_repeated_raw_boundary(self):
        def path(y):
            x=np.full((len(y),3),-100.);x[np.arange(len(y)),y]=0.;return x
        a=path([1,1,2]);self.assertLess(zone_occurrence(a,(1,2),1,3),1e-30)
        self.assertAlmostEqual(occurrence_probability(a[1:],[(1,2)]),1.)
        b=path([1,0,1,2]);self.assertAlmostEqual(zone_occurrence(b,(1,2),2,4),1.)
    def test_bruteforce(self):
        rng=np.random.default_rng(31)
        for T in range(1,6):
            a=rng.normal(size=(T,3));p=np.exp(a-a.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
            for start in range(T+1):
                for stop in range(start,T+1):
                    for q in [(1,),(1,1),(1,2),(2,1)]:
                        prob=0.
                        for path in itertools.product(range(3),repeat=T):
                            out=[];prior=0
                            for i,k in enumerate(path):
                                if start<=i<stop and k and k!=prior:out.append(k)
                                prior=k
                            if any(tuple(out[j:j+len(q)])==q for j in range(len(out)-len(q)+1)):
                                prob+=np.prod([p[j,k] for j,k in enumerate(path)])
                        got=zone_occurrence(a,q,start,stop);self.assertAlmostEqual(got,prob,places=12)
                        if start==0 and stop==T:self.assertAlmostEqual(got,occurrence_probability(a,[q]),places=12)
    def test_invalid(self):
        for zone in [(-1,2),(2,1),(0,4),(0.5,2)]:
            with self.assertRaises(ValueError):zone_occurrence(np.zeros((3,3)),(1,),*zone)
if __name__=='__main__':unittest.main()
