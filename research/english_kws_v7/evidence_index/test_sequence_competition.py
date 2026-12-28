import unittest,numpy as np
from sequence_competition import competition_paths,contrast_nll
class SequenceCompetitionTests(unittest.TestCase):
 def test_paths(self):
  p=[(1,2,3),(1,2,4),(2,3),(2,4)]
  self.assertEqual(competition_paths(p,0),((1,2,3),((1,2,4),(2,3)),((1,2,4),)))
  self.assertEqual(competition_paths(p,2),((2,3),((1,2,3),(1,2,4)),((1,2,3),(1,2,4))))
  with self.assertRaises(ValueError):competition_paths([p[0],p[0],p[2],p[3]],0)
 def test_gradient(self):
  a=-2.;b=np.array([-3.,-6.]);l,g,h=contrast_nll(a,b);eps=1e-5
  self.assertAlmostEqual(g,(contrast_nll(a+eps,b)[0]-contrast_nll(a-eps,b)[0])/(2*eps),places=8)
  for i in range(2):
   e=np.eye(2)[i]*eps;self.assertAlmostEqual(h[i],(contrast_nll(a,b+e)[0]-contrast_nll(a,b-e)[0])/(2*eps),places=8)
  self.assertAlmostEqual(g+h.sum(),0.)
if __name__=='__main__':unittest.main()
