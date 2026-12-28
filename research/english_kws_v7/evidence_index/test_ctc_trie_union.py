import unittest,itertools,numpy as np
from ctc_trie_union import union_roles
from deletion_odds import batch_mass
class CtcTrieUnionTests(unittest.TestCase):
 def test_brute(self):
  r=[[[1,2],[1,1],[]],[[2],[2,1,1]]];x=np.random.default_rng(1135).normal(size=(5,3))
  a=union_roles(x,r)
  for t,rs in zip(a,r):
   m=[batch_mass(x[None],q)[0]for q in rs];np.testing.assert_allclose(t['union'],np.logaddexp.reduce(m))
 def test_alias(self):
  self.assertIsNone(union_roles(np.zeros((5,3)),[[[1],[2]],[[2]]]))
 def test_repeat_blank(self):
  a=union_roles(np.zeros((2,3)),[[[1,1]],[[1],[1]]]);self.assertIsNone(a[0]['union']);self.assertEqual(a[0]['reachable'],0);self.assertAlmostEqual(np.exp(a[1]['union']),3)
 def test_all_probability(self):
  p=np.log(np.array([[.2,.3,.5],[.4,.1,.5]]));allpaths=[[],[1],[2],[1,2],[2,1]]
  self.assertAlmostEqual(np.exp(union_roles(p,[allpaths])[0]['union']),1.)
if __name__=='__main__':unittest.main()
