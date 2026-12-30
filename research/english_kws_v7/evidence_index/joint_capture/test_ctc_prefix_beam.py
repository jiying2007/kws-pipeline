import itertools,math,unittest
import numpy as np
from ctc_prefix_beam import decode
class TestBeam(unittest.TestCase):
 def test_exhaustive(self):
  rng=np.random.default_rng(18)
  for t in range(1,6):
   p=rng.dirichlet(np.ones(3),size=t);v={}
   for s in itertools.product(range(3),repeat=t):
    k=tuple(x for i,x in enumerate(s)if x and(i==0 or x!=s[i-1]));v[k]=v.get(k,0)+math.prod(p[i,x]for i,x in enumerate(s))
   got={k:math.exp(z)for k,z in decode(np.log(p),width=1000)}
   self.assertLess(max(abs(got.get(k,0)-x)for k,x in v.items()),1e-12)
   self.assertAlmostEqual(sum(got.values()),1)
 def test_repeat(self):
  p=np.array([[.01,.99],[.99,.01],[.01,.99]])
  self.assertEqual(decode(np.log(p),32)[0][0],(1,1))
 def test_blank(self):
  self.assertEqual(decode([[0,-math.inf]],4)[0],((),0))
 def test_rejected(self):
  with self.assertRaises(ValueError):decode([[0,float('nan')]])
if __name__=='__main__':unittest.main()
