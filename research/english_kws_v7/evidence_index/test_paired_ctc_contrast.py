import unittest,numpy as np
from paired_ctc_contrast import paired_path_loss,balanced_pair_schedule
from numpy_native_trainability import logsoftmax
class TestPairedCTCContrast(unittest.TestCase):
 def test_common_denominator_gradient(self):
  rng=np.random.default_rng(10);x=rng.normal(size=(7,5));d=rng.normal(size=x.shape);a=[[1,2]];b=[[1,3,2]]
  l,g,r=paired_path_loss(logsoftmax(x),a,b);self.assertEqual(r['common_length'],3)
  n=(paired_path_loss(logsoftmax(x+1e-5*d),a,b)[0]-paired_path_loss(logsoftmax(x-1e-5*d),a,b)[0])/2e-5
  self.assertAlmostEqual(n,float(np.sum(d*g)),places=8)
  self.assertRaises(ValueError,paired_path_loss,logsoftmax(x),a,a)
 def test_balanced_cycle(self):
  g=[dict(source='a',id=i)for i in range(3)]+[dict(source='b',id=10+i)for i in range(2)]
  rows=balanced_pair_schedule(g,6,1,5)
  self.assertEqual({q[0]for q in rows[:3]},set(range(3)));self.assertEqual({q[1]for q in rows[:2]},{10,11})
  self.assertTrue(all(q[0]<10<=q[1]for q in rows))
