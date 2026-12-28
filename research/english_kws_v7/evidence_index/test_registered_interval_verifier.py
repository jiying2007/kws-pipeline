import unittest
import numpy as np
from registered_interval_verifier import features,binary_loss_gradient,score
class RegisteredIntervalVerifierTest(unittest.TestCase):
 def test_feature_contract(self):
  x=features(.2,.3,.4,.1,.2,8,10);self.assertEqual(x.shape,(9,));self.assertAlmostEqual(x[3],.2);self.assertAlmostEqual(x[7],.8)
  with self.assertRaises(ValueError):features(.2,.3,.4,.1,.2,0,10)
 def test_gradients(self):
  r=np.random.default_rng(11);x=r.normal(size=(7,3));y=np.array([0,1,0,1,1,0,1],float)
  for p in ([r.normal(size=3),np.zeros(1)],[r.normal(size=(3,4)),np.zeros(4),r.normal(size=4),np.zeros(1)]):
   l,g=binary_loss_gradient(x,y,p)
   for k,w in enumerate(p):
    for idx in np.ndindex(w.shape):
     a=[v.copy()for v in p];b=[v.copy()for v in p];a[k][idx]+=1e-5;b[k][idx]-=1e-5
     self.assertAlmostEqual(g[k][idx],(binary_loss_gradient(x,y,a)[0]-binary_loss_gradient(x,y,b)[0])/2e-5,places=6)
   self.assertEqual(score(x,p).shape,(7,))
