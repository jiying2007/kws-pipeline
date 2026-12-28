import unittest,numpy as np
from context_role_mass import variant_masses
class ContextRoleMassTests(unittest.TestCase):
 def test_impossible_variant_reverses_mean_not_union(self):
  x=np.log([[.05,.40,.45,.10]])
  v=variant_masses(x,[0],None,[],[[[1]],[[2],[3,3]]],[])
  self.assertEqual(v['status'],'COMPARABLE')
  a,b=v['roles'];self.assertAlmostEqual(np.exp(a['union']),.4);self.assertAlmostEqual(np.exp(b['union']),.45);self.assertAlmostEqual(np.exp(b['mean']),.225);self.assertEqual(b['reachable'],1)
 def test_unreachable_not_alias(self):
  x=np.log([[.05,.4,.45,.1]])
  self.assertEqual(variant_masses(x,[0],None,[],[[[1]],[[3,3]]],[])['status'],'UNREACHABLE_ROLE')
  self.assertEqual(variant_masses(x,[0],None,[],[[[1]],[[1]]],[])['status'],'CROSSROLE_ALIAS')
if __name__=='__main__':unittest.main()
