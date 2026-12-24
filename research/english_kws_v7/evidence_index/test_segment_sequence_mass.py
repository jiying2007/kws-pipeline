import unittest,numpy as np
from segment_sequence_mass import exact_mass
class ExactMass(unittest.TestCase):
 def test_brute(self):
  x=np.random.default_rng(44).normal(size=(3,2,3));m={}
  def rec(t,seq,s):
   if t==3:m[seq]=np.logaddexp(m.get(seq,-np.inf),s);return
   for d in range(1,min(2,3-t)+1):
    for c in range(3):rec(t+d,seq+((c,) if c else ()),s+x[t+d-1,d-1,c])
  rec(0,(),0.)
  for seq,v in m.items():self.assertAlmostEqual(v,exact_mass(x,list(seq)),places=11)
  self.assertEqual(exact_mass(x,[1,2,1,2]),-np.inf)
  with self.assertRaises(ValueError):exact_mass(x,[0])
 def test_path_is_not_sequence_map(self):
  from segment_emission import decode
  x=np.log(np.array([[[.6,.4]],[[.6,.4]]]))
  pred,score,_,z=decode(x)
  self.assertEqual(pred,[])
  self.assertAlmostEqual(np.exp(score),.36)
  self.assertAlmostEqual(np.exp(exact_mass(x,[1])-z),.48)
if __name__=='__main__':unittest.main()
