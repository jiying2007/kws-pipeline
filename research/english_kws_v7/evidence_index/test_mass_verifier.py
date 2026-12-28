import unittest,numpy as np
from mass_verifier import fit_mass_verifier,predict_mass_verifier
class MassVerifierTests(unittest.TestCase):
 def test_fit(self):
  x=np.array([[-3,1],[-2,1],[-1,1],[1,1],[2,1],[3,1]],float);y=np.array([0,0,0,1,1,1],bool)
  m,s,b,l=fit_mass_verifier(x,y);p=predict_mass_verifier(x,m,s,b)
  self.assertTrue(np.all(np.diff(p)>0));self.assertTrue(np.all(np.diff(l)<=1e-12));self.assertGreater(p[-1],.5)
 def test_invariants(self):
  with self.assertRaises(ValueError):fit_mass_verifier(np.zeros((3,1)),np.zeros(3,bool))
  with self.assertRaises(ValueError):predict_mass_verifier(np.zeros((3,1)),[0],[0],[0,0])
if __name__=='__main__':unittest.main()
