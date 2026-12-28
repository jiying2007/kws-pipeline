import unittest,itertools,numpy as np
from cascade_budget import threshold_for_budget,causal_subsequence_score
class CascadeBudgetTests(unittest.TestCase):
 def test_ties(self):
  a=np.array([1,2,2,3]);t=threshold_for_budget(a,.5);self.assertEqual(sum(a>=t),1)
  self.assertEqual(sum(a>=threshold_for_budget(a,0)),0);self.assertEqual(sum(a>=threshold_for_budget(a,1)),4)
 def test_brute(self):
  rng=np.random.default_rng(5);a=rng.normal(size=(8,6));q=[2,1,4];ref=max(sum(a[i,k]for i,k in zip(idx,q))/len(q)for idx in itertools.combinations(range(len(a)),len(q)));self.assertAlmostEqual(causal_subsequence_score(a,q),ref)
 def test_causal_and_empty(self):
  self.assertEqual(causal_subsequence_score(np.ones((1,4)),[1,2]),-1e9)
  with self.assertRaises(ValueError):threshold_for_budget([],0.2)
if __name__=='__main__':unittest.main()
