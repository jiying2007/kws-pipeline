import sys,itertools,unittest,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v1338_ordered_evidence'))
from ordered import substring_mass
from nested import exact_sequence_mass,nested_partition
class Tests(unittest.TestCase):
 def test_fixture(self):
  p=np.array([[.1,.9,0,0],[.1,0,.9,0],[.1,0,0,.9]])
  b=substring_mass(p,(1,2),0)[0];e=substring_mass(p,(1,2,3),0)[0]
  self.assertAlmostEqual(b,.81);self.assertAlmostEqual(e,.729);self.assertAlmostEqual(exact_sequence_mass(p,(1,2),0),.081)
  np.testing.assert_allclose(nested_partition(b,e),[.081,.729,.19])
 def test_brute(self):
  rng=np.random.default_rng(1339)
  for t in range(1,6):
   p=rng.random((t,4));p/=p.sum(1,keepdims=True)
   for query in [(),(1,),(1,1),(1,2),(2,1),(1,2,1)]:
    expect=0.
    for raw in itertools.product(range(4),repeat=t):
     out=[];last=0
     for c in raw:
      if c!=last and c not in (0,3):out.append(c)
      last=c
     if tuple(out)==query:expect+=np.prod(p[np.arange(t),raw])
    self.assertAlmostEqual(exact_sequence_mass(p,query,0,(3,)),expect,places=12)
 def test_inclusion(self):
  rng=np.random.default_rng(1339)
  for t in range(1,9):
   p=rng.random((t,4));p/=p.sum(1,keepdims=True)
   b=substring_mass(p,(1,),0,(3,))[0];e=substring_mass(p,(1,2),0,(3,))[0]
   self.assertGreaterEqual(b+1e-12,e);self.assertAlmostEqual(sum(nested_partition(b,e)),1)
 def test_invalid(self):
  with self.assertRaises(ValueError):nested_partition(.2,.3)
  with self.assertRaises(ValueError):exact_sequence_mass([[.1,.2]],(1,),0)
if __name__=='__main__':unittest.main()
