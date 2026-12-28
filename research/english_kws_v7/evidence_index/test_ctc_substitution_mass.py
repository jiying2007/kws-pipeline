import unittest,itertools,numpy as np
from ctc_substitution_mass import substitution_mass,mass_features
class SubstitutionMassTests(unittest.TestCase):
 def test_exhaustive(self):
  p=np.random.default_rng(1173).uniform(.1,1,(5,4));p/=p.sum(1,keepdims=True)
  for q in ((1,1),(1,2),(1,2,3)):
   exact=sub=any_len=0.
   for seq in itertools.product(range(4),repeat=5):
    y=tuple(c for i,c in enumerate(seq)if c and (not i or c!=seq[i-1]));v=np.prod([p[i,c]for i,c in enumerate(seq)])
    if len(y)!=len(q):continue
    any_len+=v;d=sum(a!=b for a,b in zip(y,q))
    exact+=v*(d==0);sub+=v*(d==1)
   np.testing.assert_allclose(substitution_mass(np.log(p),q),[exact,sub,any_len],atol=1e-12)
 def test_invalid_and_unreachable(self):
  self.assertEqual(substitution_mass(np.zeros((0,4)),(1,2)),(0.,0.,0.))
  with self.assertRaises(ValueError):substitution_mass(np.zeros((2,4)),(0,1))
  self.assertTrue(np.isfinite(mass_features(np.zeros((1,4)),(1,1),0)).all())
if __name__=='__main__':unittest.main()
