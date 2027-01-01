import itertools,unittest,numpy as np
from stream import slot_scores
class Test(unittest.TestCase):
 def test_geometry(self):
  rng=np.random.default_rng(7);lp=np.log(rng.uniform(.01,.8,(20,5)))
  ends=np.array([3,5,9,14]);q=[2,1,2]
  a=slot_scores(lp,q,ends,window=8)
  for i,e in enumerate(ends):
   for j,limit in enumerate((8,4)):
    paths=[ts for ts in itertools.combinations(range(max(0,e-8),e),len(q))if ts[-1]>=e-limit]
    expected=np.log(np.mean([np.exp(sum(lp[t,k]for t,k in zip(ts,q)))for ts in paths]))/len(q)
    self.assertAlmostEqual(a[j][i],expected,places=12)
 def test_no_future(self):
  rng=np.random.default_rng(8);lp=np.log(rng.uniform(.01,.8,(20,4)));v=slot_scores(lp,[1,2],np.array([10]));lp[10:]=0
  np.testing.assert_array_equal(v,slot_scores(lp,[1,2],np.array([10])))
if __name__=='__main__':unittest.main()
