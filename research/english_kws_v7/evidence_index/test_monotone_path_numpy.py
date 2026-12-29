import unittest,itertools,importlib.util
import numpy as np
from monotone_path_numpy import monotone_path_score
class MonotonePathNumpyTests(unittest.TestCase):
 def test_exhaustive(self):
  rng=np.random.default_rng(123)
  for T in range(3,8):
   for L in range(1,4):
    a=rng.normal(size=(T,L))
    for G in (1,2,3):
     paths=[sum(a[t,k]for k,t in enumerate(path))-.03*sum(v-u-1 for u,v in zip(path[:-1],path[1:]))for path in itertools.combinations(range(T),L)if all(v-u<=G for u,v in zip(path[:-1],path[1:]))]
     self.assertAlmostEqual(monotone_path_score(a,G),max(paths)/L,places=12)
 @unittest.skipUnless(importlib.util.find_spec('torch') is not None,'optional torch research dependency')
 def test_torch_parity(self):
  import torch
  from monotone_query_match import monotone_features
  rng=np.random.default_rng(17);a=rng.normal(size=(5,9,4)).astype(np.float32)
  x=monotone_features(torch.tensor(a),torch.tensor([9]*5),torch.tensor([4]*5),max_gap=3).detach().numpy()[:,0]
  np.testing.assert_allclose(x,[monotone_path_score(v,3)for v in a],rtol=1e-6,atol=1e-6)
if __name__=='__main__':unittest.main()
