import unittest,itertools
import numpy as np
from ctc_recent_completion import recent_completion_batch
from ctc_occurrence import occurrence_probability
from acoustic_event_contract import acoustic_negative,timing_valid,acoustic_late_overlap
class CTCRecentCompletionTests(unittest.TestCase):
 def test_exhaustive(self):
  rng=np.random.default_rng(44)
  for T in range(1,6):
   a=rng.normal(size=(T,3));p=np.exp(a-a.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
   for n in range(1,T+1):
    for q in [(1,),(1,1),(1,2),(1,2,1)]:
     prob=0.
     for path in itertools.product(range(3),repeat=T):
      out=[];prev=0;hit=False
      for i,k in enumerate(path):
       if k and k!=prev:
        out.append(k)
        if i>=T-n and tuple(out[-len(q):])==q:hit=True
       prev=k
      if hit:prob+=np.prod([p[j,k]for j,k in enumerate(path)])
     got=recent_completion_batch([a],q,n)[0];self.assertAlmostEqual(got,prob,places=12)
     if n==T:self.assertAlmostEqual(got,occurrence_probability(a,[q]),places=12)
 def test_earlier_and_new_repeat(self):
  def path(ids):
   a=np.full((len(ids),3),-100.);a[np.arange(len(ids)),ids]=0.;return a
  a=recent_completion_batch([path([1,2,0,0]),path([1,2,0,1,2]),path([1,0,2])],(1,2),1)
  np.testing.assert_allclose(a,[0,1,1],atol=1e-12)
 def test_event_boundary(self):
  r=dict(positive='a',lo=12800,start=15300,end=28442,cut=43520)
  self.assertFalse(acoustic_negative(r,'a'));self.assertTrue(acoustic_late_overlap(r,'a'));self.assertFalse(timing_valid(r,'a'));self.assertTrue(acoustic_negative(r,'b'))
  r['lo']=r['end'];self.assertTrue(acoustic_negative(r,'a'))
if __name__=='__main__':unittest.main()
