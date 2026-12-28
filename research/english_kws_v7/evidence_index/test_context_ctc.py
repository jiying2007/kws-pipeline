import itertools,unittest
import numpy as np
from context_ctc import masked_ctc,context_roles,viterbi_occurrences
from deletion_odds import batch_mass
class ContextCtcTests(unittest.TestCase):
 def test_unmasked(self):
  rng=np.random.default_rng(17);x=rng.normal(size=(6,4))
  for q in [[],[1],[1,1],[1,2,1],[2,3,1]]:
   np.testing.assert_allclose(masked_ctc(x,q),batch_mass(x[None],q)[0])
 def test_exact_support(self):
  x=np.zeros((4,3))
  # only label 1 frames in [0,2) and 2 in [2,4). Brute enumerate paths.
  n=0
  for p in itertools.product(range(3),repeat=4):
   q=[]
   for i,t in enumerate(p):
    if t and (i==0 or t!=p[i-1]):q.append(t)
   if q==[1,2] and all(t==0 or (t==1 and i<2)or(t==2 and i>=2)for i,t in enumerate(p)):n+=1
  np.testing.assert_allclose(np.exp(masked_ctc(x,[1,2],[(0,2),(2,4)])),n)
 def test_no_future(self):
  x=np.zeros((4,3));self.assertTrue(np.isneginf(masked_ctc(x,[1],[(4,4)])))
 def test_alias(self):
  self.assertIsNone(context_roles(np.zeros((5,3)),np.arange(5),None,[(1,)],[[[2]],[[2]]],[(2,)]))
 def test_competition(self):
  x=np.zeros((8,4));r=context_roles(x,np.arange(8),(2,6),[(1,)],[[[2]],[[3]]],[(1,)],0)
  np.testing.assert_allclose(r[0],r[1])
 def test_bad_clock(self):
  with self.assertRaises(ValueError):context_roles(np.zeros((2,3)),[1,1],None,[],[[[1]],[[2]]],[])
 def test_viterbi_repeat(self):
  x=np.zeros((3,3));score,path,spans=viterbi_occurrences(x,[1,1]);self.assertEqual(spans,[(0,1),(2,3)]);np.testing.assert_array_equal(path,[1,2,3])
  self.assertIsNone(viterbi_occurrences(x[:2],[1,1]))
if __name__=='__main__':unittest.main()
