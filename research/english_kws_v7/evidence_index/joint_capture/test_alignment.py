import itertools,unittest,numpy as np
from pathlib import Path
from alignment import RecentAlignment
P=Path(__file__).resolve().parent
class Tests(unittest.TestCase):
 def setUp(self):self.k=RecentAlignment(P/'libviterbi.so')
 def brute(self,p,q,R):
  best=-np.inf
  for a in range(len(p)):
   for b in range(max(a,len(p)-R),len(p)):
    for seq in itertools.product(range(p.shape[1]),repeat=b-a+1):
     if seq[0]!=q[0] or seq[-1]!=q[-1] or len(seq)>1 and seq[-2]==seq[-1]:continue
     d=[v for i,v in enumerate(seq)if v and(i==0 or v!=seq[i-1])]
     if d==q:best=max(best,sum(np.log(p[t,v])for t,v in enumerate(seq,start=a)))
  return best
 def test_exhaustive(self):
  rng=np.random.default_rng(3)
  for T in range(1,6):
   p=rng.random((T,3));p/=p.sum(1,keepdims=True)
   for q in ([1],[1,1],[1,2],[2,1,2]):
    for R in range(1,T+1):
     v=self.k.solve(np.log(p),q,R);b=self.brute(p,q,R)
     if np.isfinite(b):self.assertAlmostEqual(v[0],b,places=5)
     else:self.assertIsNone(v)
 def test_repeated_token(self):
  p=np.array([[.01,.98,.01],[.98,.01,.01],[.01,.98,.01]])
  v=self.k.solve(np.log(p),[1,1],1);self.assertEqual(v[1].tolist(),[0,2]);self.assertEqual(v[2].tolist(),[0,2])
 def test_suffix_not_used(self):
  p=np.full((6,3),1/3);x=np.arange(18).reshape(6,3);a=self.k.summarize(x[:4],np.log(p[:4]),[1,2],2)
  x[4:]=-99;p[4:]=[.01,.01,.98];b=self.k.summarize(x[:4],np.log(p[:4]),[1,2],2);np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1])
if __name__=='__main__':unittest.main()
