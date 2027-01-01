import itertools,unittest,math
import numpy as np
from interval import normalized,log_partition,feasible
class Test(unittest.TestCase):
 def test_no_evidence(self):
  for n,count in ((6,15),(12,495)):
   x=np.zeros((4,n));s,z=normalized(x,np.ones_like(x,bool));self.assertAlmostEqual(s,0);self.assertAlmostEqual(z,math.log(count))
 def test_exhaustive(self):
  rng=np.random.default_rng(1343)
  for m,n in itertools.product(range(1,5),range(1,8)):
   x=rng.normal(size=(m,n));w=rng.normal(size=x.shape);a=rng.random(x.shape)>.25
   for lo,hi in ((1,None),(2,3),(1,2)):
    paths=[p for p in itertools.combinations(range(n),m)if all(a[j,k]for j,k in enumerate(p))and all(v-u>=lo and (hi is None or v-u<=hi)for u,v in zip(p,p[1:]))]
    z=[sum(w[j,k]for j,k in enumerate(p))for p in paths];q=[r+sum(x[j,k]for j,k in enumerate(p))for r,p in zip(z,paths)]
    score,total=normalized(x,a,w,lo,hi)
    if not paths:self.assertIsNone(score);continue
    self.assertAlmostEqual(total,np.logaddexp.reduce(z));self.assertAlmostEqual(score,np.logaddexp.reduce(q)-total)
 def test_same_slot_and_gap(self):
  self.assertFalse(feasible([[1,0],[1,0]]));self.assertTrue(feasible([[1,0],[0,1]]))
  s,z=normalized(np.zeros((2,3)),np.array([[1,0,0],[0,0,1]],bool),max_gap=1);self.assertIsNone(s)
 def test_shared_prior(self):
  a=np.ones((4,12),bool);w=np.arange(48).reshape(4,12)*.03;s,z=normalized(np.ones_like(w)*.5,a,w);self.assertAlmostEqual(s,2.)
if __name__=='__main__':unittest.main()
