import unittest,itertools
import numpy as np
from ctc_endpoint_loss import endpoint_loss_gradient
from numpy_native_trainability import logsoftmax
class TestCTCEndpointLoss(unittest.TestCase):
 def test_brute_and_gradient(self):
  rng=np.random.default_rng(661);x=rng.normal(size=(5,3));p=logsoftmax(x);q=[1,1,2]
  z=[]
  for a in itertools.product(range(3),repeat=5):
   collapsed=[v for i,v in enumerate(a)if v and(i==0 or v!=a[i-1])]
   if a[0]==1 and a[-1]==2 and collapsed==q:z.append(sum(p[i,v]for i,v in enumerate(a)))
  v,g=endpoint_loss_gradient(p,q);self.assertAlmostEqual(v,-float(np.logaddexp.reduce(z))/len(q))
  for i,j in ((0,0),(2,1),(4,2)):
   d=np.zeros_like(x);d[i,j]=1e-5;num=(endpoint_loss_gradient(logsoftmax(x+d),q)[0]-endpoint_loss_gradient(logsoftmax(x-d),q)[0])/2e-5
   self.assertAlmostEqual(num,g[i,j],places=6)
 def test_single_phone(self):
  p=logsoftmax(np.ones((3,3)));v,g=endpoint_loss_gradient(p,[1]);self.assertAlmostEqual(v,-3*p[0,1]);self.assertEqual(g.shape,p.shape)
 def test_unreachable(self):
  with self.assertRaises(ValueError):endpoint_loss_gradient(logsoftmax(np.ones((2,3))),[1,1])
if __name__=='__main__':unittest.main()
