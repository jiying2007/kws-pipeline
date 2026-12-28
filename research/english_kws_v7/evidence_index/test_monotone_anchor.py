import unittest,numpy as np,itertools
from monotone_anchor import monotone_anchors
from numpy_native_trainability import greedy
class MonotoneAnchorTests(unittest.TestCase):
 def test_exact(self):
  p=np.random.default_rng(1).normal(size=(5,3))
  for y in ([1,2],[1,1],[2]):
   a,path=monotone_anchors(p,y);lab=np.zeros(2*len(y)+1,int);lab[1::2]=y
   best=max(sum(p[t,k]for t,k in enumerate(q))for q in itertools.product(range(3),repeat=5)if greedy(np.eye(3)[list(q)])==y)
   self.assertAlmostEqual(sum(p[t,k]for t,k in enumerate(lab[path])),best)
   self.assertTrue((np.diff(a)>0).all())
 def test_repeated_requires_silence(self):
  p=np.zeros((3,2));a,path=monotone_anchors(p,[1,1]);np.testing.assert_array_equal(a,[0,2])
 def test_invalid(self):
  with self.assertRaises(ValueError):monotone_anchors(np.zeros((2,2)),[1,1])
if __name__=='__main__':unittest.main()
