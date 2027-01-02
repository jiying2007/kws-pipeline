import unittest,numpy as np,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v1356_ownership'))
from ownership import raw_competing,diagnostics
from rerank import evaluate
class Tests(unittest.TestCase):
 def test_toy(self):
  p=np.repeat(np.array([[159,93,63,685],[707,211,14,68],[8,564,308,120],[847,1,122,30],[624,2,373,1]])/1000.,6,axis=0)
  x=np.log(p);a=evaluate(x,[0,1,2],np.array([30]));self.assertEqual(a['raw_bin'][0],0);self.assertEqual(a['rerank_bin'][0],2);self.assertAlmostEqual(np.exp(a['raw_first'][0]),.179431,places=6);self.assertAlmostEqual(np.exp(a['rerank'][0]),.305551,places=6)
 def test_lazy_exact(self):
  rng=np.random.default_rng(1357)
  for _ in range(20):
   p=rng.dirichlet(np.ones(8),size=75);x=np.log(p);q=[int(i)for i in rng.integers(0,8,3)];ends=np.arange(8,76,4)
   a=evaluate(x,q,ends);b=evaluate(x,q,ends,False)
   for key in ('raw','raw_first','rerank','raw_bin','rerank_bin'):np.testing.assert_array_equal(a[key],b[key])
   r,c=raw_competing(x,q,ends);np.testing.assert_allclose(c,a['raw_first'],atol=1e-12);self.assertLessEqual(a['evaluated_cells'],b['evaluated_cells'])
 def test_future_invariance(self):
  rng=np.random.default_rng(18);x=np.log(rng.dirichlet(np.ones(9),size=60));a=evaluate(x,[2,7,5],np.array([40]));x[40:]=0;b=evaluate(x,[2,7,5],np.array([40]));np.testing.assert_array_equal(a['rerank'],b['rerank'])
 def test_tie(self):
  x=np.full((60,5),np.log(.2));a=evaluate(x,[0,1,2],np.array([40]));b=evaluate(x,[0,1,2],np.array([40]),False);np.testing.assert_array_equal(a['rerank_bin'],b['rerank_bin']);np.testing.assert_array_equal(a['rerank'],b['rerank'])
if __name__=='__main__':unittest.main()
