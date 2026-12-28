import itertools,unittest,numpy as np
from ctc_occurrence import occurrence_probability,occurrence_curve
class CtcOccurrenceTests(unittest.TestCase):
 def test_exact_exhaustive(self):
  p=np.random.default_rng(5).random((5,4));p/=p.sum(1,keepdims=True);v=[(1,2),(2,2),(1,2,3)]
  a=0
  for path in itertools.product(range(4),repeat=5):
   q=tuple(k for i,k in enumerate(path)if k and (i==0 or k!=path[i-1]))
   if any(q[i:i+len(t)]==t for t in v for i in range(len(q)-len(t)+1)):a+=np.prod([p[i,k]for i,k in enumerate(path)])
  self.assertAlmostEqual(occurrence_probability(np.log(p),v),a,places=12)
 def test_duplicate_union(self):
  x=np.zeros((6,3));self.assertAlmostEqual(occurrence_probability(x,[(1,2)]),occurrence_probability(x,[(1,2),(1,2)]))
 def test_unreachable_repeat(self):
  self.assertEqual(occurrence_probability(np.zeros((2,3)),[(1,1)]),0)
 def test_literal_boundary(self):
  x=np.full((3,4),-100.);x[0,1]=x[1,3]=x[2,2]=0
  self.assertLess(occurrence_probability(x,[(1,2)]),1e-30)
 def test_invalid(self):
  with self.assertRaises(ValueError):occurrence_probability(np.zeros((2,3)),[()])
 def test_curve_prefix_parity(self):
  x=np.random.default_rng(7).normal(size=(9,4));q=[(1,2),(2,2)];z=occurrence_curve(x,q);np.testing.assert_allclose(z,[occurrence_probability(x[:i],q)for i in range(1,len(x)+1)],atol=1e-12);self.assertTrue(np.all(np.diff(z)>=0))
if __name__=='__main__':unittest.main()
