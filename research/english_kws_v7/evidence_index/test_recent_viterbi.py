import unittest,itertools,numpy as np
from recent_viterbi import best_recent
class Test(unittest.TestCase):
 def brute(self,x,q,last):
  a=x-np.logaddexp.reduce(x,axis=1,keepdims=True);best=-np.inf
  for path in itertools.product(range(x.shape[1]),repeat=len(x)):
   seq=[];old=0;hit=False
   for t,c in enumerate(path):
    if c and c!=old:
     seq.append(c);hit=hit or (t>=len(x)-last and tuple(seq[-len(q):])==q)
    old=c
   if hit:best=max(best,sum(a[t,c]for t,c in enumerate(path)))
  return best
 def test_exhaustive(self):
  g=np.random.default_rng(44)
  for _ in range(10):
   a=g.normal(size=(5,4))
   for q in ((1,2),(1,1),(2,1,2)):
    for last in (1,3):
     r=best_recent(a,q,last);self.assertAlmostEqual(r['logp'],self.brute(a,q,last),places=10)
 def test_impossible(self):self.assertIsNone(best_recent(np.zeros((2,3)),(1,1),1))
 def test_early_only(self):
  x=np.full((4,3),-10.);x[0,1]=0;x[1,2]=0;x[2:,0]=0
  r=best_recent(x,(1,2),1);self.assertEqual(r['completion'],3)
 def test_invalid(self):
  with self.assertRaises(ValueError):best_recent(np.zeros((4,3)),(0,),1)
if __name__=='__main__':unittest.main()
