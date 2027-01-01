import unittest,itertools,math
import numpy as np
from phone_observer import ctc,event
class Test(unittest.TestCase):
 def test_exact_small(self):
  rng=np.random.default_rng(123)
  for T in range(1,5):
   for seq in ((),(1,),(1,1),(1,2),(2,1)):
    p=rng.dirichlet([1.,1.,1.],size=T)
    truth=0.
    for x in itertools.product(range(3),repeat=T):
     y=[a for k,a in enumerate(x)if (k==0 or a!=x[k-1])and a!=0]
     if y==list(seq):truth+=math.prod(p[k,a]for k,a in enumerate(x))
    self.assertAlmostEqual(math.exp(ctc(np.log(p),seq,0)),truth,places=12)
 def test_unknown_not_negative(self):
  r=dict(kind='pos',phone_margin=None,score=6)
  self.assertEqual(event(r,0,-9),'miss')
if __name__=='__main__':unittest.main()
