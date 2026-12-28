import itertools,unittest
import numpy as np
from source_quota import assign_sources
class SourceQuotaTests(unittest.TestCase):
    def test_exhaustive(self):
        for seed in range(5):
            a=np.random.default_rng(seed).integers(-2,5,(6,3));q=[2,2,2]
            valid=[]
            for x in itertools.product(range(3),repeat=6):
                if tuple(x.count(k)for k in range(3))!=tuple(q):continue
                valid.append((sum(a[i,j]for i,j in enumerate(x)),x))
            for maximize in (True,False):
                expect=sorted(valid,key=lambda x:((-x[0]if maximize else x[0]),x[1]))[0]
                chosen,score=assign_sources(a,q,maximize)
                self.assertEqual(chosen,expect[1]);self.assertEqual(score,expect[0])
    def test_ties_and_zero(self):
        a=np.zeros((4,3));x,v=assign_sources(a,[2,0,2]);self.assertEqual(x,(0,0,2,2));self.assertEqual(v,0)
    def test_reject(self):
        for a,q in (([[1,2]],[0,0]),([[1,np.nan]],[1,0]),([[1,2]],[1.,0]),([[1,2]],[-1,2])):
            with self.assertRaises(ValueError):assign_sources(a,q)
if __name__=='__main__':unittest.main()
