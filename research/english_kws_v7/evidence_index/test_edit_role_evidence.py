import unittest,itertools,numpy as np
from edit_role_evidence import edit_role_mass,edit_role_loss
from numpy_native_trainability import logsoftmax
class TestEditRoleEvidence(unittest.TestCase):
 def test_exact_against_enumeration(self):
  p=logsoftmax(np.random.default_rng(3).normal(size=(4,3)));r=[[(1,2)],[(1,)],[(2,1)],[(1,1,2)]]
  a=edit_role_mass(p,r);e=np.zeros(4)
  for path in itertools.product(range(3),repeat=4):
   y=tuple(x for i,x in enumerate(path)if x and(i==0 or path[i-1]!=x))
   for i,rr in enumerate(r):
    if y in rr:e[i]+=np.exp(sum(p[t,x]for t,x in enumerate(path)))
  np.testing.assert_allclose(np.exp(a['log_mass']),e,atol=1e-14)
  self.assertAlmostEqual(a['union']+a['outside'],1)
 def test_distinct_alternatives_and_overlap(self):
  p=logsoftmax(np.zeros((5,4)));a=edit_role_mass(p,[[(1,2),(2,1)],[(1,)]])
  self.assertAlmostEqual(a['log_mass'][0]-a['log_mean_mass'][0],np.log(2))
  self.assertRaises(ValueError,edit_role_mass,p,[[(1,)],[(1,)]])
 def test_gradient(self):
  rng=np.random.default_rng(4);x=rng.normal(size=(8,5));d=rng.normal(size=x.shape);r=[[(1,2),(1,3)],[(1,)],[(1,4)],[(1,4,2)]]
  l,g=edit_role_loss(logsoftmax(x),r,0)
  a=edit_role_loss(logsoftmax(x+1e-5*d),r,0)[0];b=edit_role_loss(logsoftmax(x-1e-5*d),r,0)[0]
  self.assertAlmostEqual((a-b)/2e-5,float(np.sum(g*d)),places=8)
  self.assertGreater(l,0)
