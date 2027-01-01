import itertools,unittest
import numpy as np
from feasible import feasible,batch_gates
class Test(unittest.TestCase):
 def test_counterexample(self):
  x=np.array([[1,8,-4],[-4,1,-1]])
  self.assertEqual(feasible(x),[0,1]);a,b=batch_gates(x,[3]);self.assertFalse(a[0]);self.assertTrue(b[0])
 def test_strict(self):
  self.assertIsNone(feasible([[1,0],[0,0]]));self.assertIsNone(feasible([[0,1],[0,1]]))
 def test_enumerate(self):
  rng=np.random.default_rng(1341)
  for m in range(1,6):
   for n in range(1,8):
    for _ in range(20):
     x=rng.integers(-2,3,(m,n));truth=any(all(x[i,t]>0 for i,t in enumerate(path))for path in itertools.combinations(range(n),m))
     self.assertEqual(feasible(x)is not None,truth)
     self.assertEqual(bool(batch_gates(x,[n],width=n)[1][0]),truth)
 def test_batch_legacy(self):
  from pathlib import Path
  import sys
  sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v1338_ordered_evidence'))
  from ordered import ordered
  rng=np.random.default_rng(42)
  for _ in range(100):
   x=rng.integers(-2,4,(3,20));ends=np.arange(1,21);a,b=batch_gates(x,ends,width=8)
   for i,e in enumerate(ends):
    xx=x[:,max(0,e-8):e]
    expected=False if xx.shape[1]<3 else ordered(xx)[1]>0
    self.assertEqual(bool(a[i]),expected)
    self.assertEqual(bool(b[i]),feasible(xx)is not None)
if __name__=='__main__':unittest.main()
