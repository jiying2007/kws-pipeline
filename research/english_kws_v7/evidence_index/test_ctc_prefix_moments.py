import itertools,unittest
import numpy as np
from ctc_prefix_moments import collapsed_counts,exact_path_mass,partition_mass
class PrefixMomentTests(unittest.TestCase):
 def test_exhaustive(self):
  p=np.array([[.2,.7,.1],[.3,.3,.4],[.4,.5,.1]])
  mass={};counts=np.zeros(3)
  for a in itertools.product(range(3),repeat=3):
   q=tuple(v for k,v in enumerate(a)if v and(k==0 or v!=a[k-1]));m=np.prod(p[np.arange(3),a]);mass[q]=mass.get(q,0)+m
   for i in q:counts[i]+=m
  np.testing.assert_allclose(counts,collapsed_counts(np.log(p)),atol=1e-14)
  for q,m in mass.items():self.assertAlmostEqual(m,exact_path_mass(np.log(p),q),places=14)
  np.testing.assert_allclose(partition_mass(np.log(p),[(),(1,),(1,1)]),[mass[()],mass[(1,)],mass[(1,1)],1-mass[()]-mass[(1,)]-mass[(1,1)]])
 def test_non_monotone_counts(self):
  p=np.array([[.1,.9],[.1,.9],[.9,.1],[.1,.9]])
  self.assertGreater(collapsed_counts(np.log(p))[1],1)
  self.assertAlmostEqual(exact_path_mass(np.log(p),(1,1,1)),0.)
 def test_bad_partition(self):
  with self.assertRaises(ValueError):partition_mass(np.zeros((2,3)),[(1,),(1,)])
  with self.assertRaises(ValueError):exact_path_mass(np.zeros((2,3)),(0,))
if __name__=='__main__':unittest.main()
