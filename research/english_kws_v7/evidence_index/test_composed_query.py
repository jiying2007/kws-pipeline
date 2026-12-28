import unittest,numpy as np
from composed_query import compose_variants,conditional_component
from ctc_occurrence import occurrence_probability
class ComposedQueryTests(unittest.TestCase):
 def test_boundary_only(self):
  p=compose_variants([(1,2)],[(3,4)],[(),(5,)])
  self.assertEqual(p,[(1,2,3,4),(1,2,5,3,4)])
 def test_no_missing(self):
  with self.assertRaises(ValueError):compose_variants([()],[(2,)])
 def test_subset(self):
  x=np.random.default_rng(2).normal(size=(9,6));p=compose_variants([(1,2)],[(3,4)],[(),(5,)])
  a=occurrence_probability(x,p);b=occurrence_probability(x,[(3,4)]);self.assertLessEqual(a,b+1e-12);self.assertTrue(0<=conditional_component(a,b)<=1)
 def test_invalid_ratio(self):
  with self.assertRaises(ValueError):conditional_component(.8,.2)
if __name__=='__main__':unittest.main()
