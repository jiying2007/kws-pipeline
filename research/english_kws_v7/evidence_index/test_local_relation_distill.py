import unittest
import numpy as np
from local_relation_distill import local_relation
class TestLocalRelationDistill(unittest.TestCase):
 def test_gradient(self):
  rng=np.random.default_rng(690);a=[rng.normal(size=(7,3))for _ in range(4)];b=[rng.normal(size=(7,5))for _ in range(4)];sp=[(1,5),(2,6),(0,4),(3,7)]
  v,g=local_relation(a,b,sp);self.assertGreaterEqual(v,0)
  for i,t,j in [(0,0,1),(1,3,0),(3,6,2)]:
   x=[q.copy()for q in a];x[i][t,j]+=1e-5;p=local_relation(x,b,sp)[0];x[i][t,j]-=2e-5;m=local_relation(x,b,sp)[0];self.assertAlmostEqual((p-m)/2e-5,g[i][t,j],places=6)
 def test_identical_geometry(self):
  r=np.random.default_rng(1);a=[r.normal(size=(5,4))for _ in range(3)];v,g=local_relation(a,a,[(1,4)]*3);self.assertAlmostEqual(v,0);self.assertTrue(all(np.max(abs(z))<1e-10 for z in g))
if __name__=='__main__':unittest.main()
