import unittest,numpy as np
from sequence_supervision import mixed_sequence_gradient
from numpy_native_trainability import logsoftmax,ctc_loss_gradient
class TestSequenceSupervision(unittest.TestCase):
 def test_gradient(self):
  r=np.random.default_rng(1154);x=r.normal(size=(6,4));a=[1,2,1];b=[1,3];loss,g=mixed_sequence_gradient(logsoftmax(x),a,b)
  for t,k in np.ndindex(x.shape):
   q=x.copy();q[t,k]+=1e-5;z=x.copy();z[t,k]-=1e-5
   num=(mixed_sequence_gradient(logsoftmax(q),a,b)[0]-mixed_sequence_gradient(logsoftmax(z),a,b)[0])/2e-5
   self.assertAlmostEqual(num,g[t,k],places=7)
 def test_identity_and_weight(self):
  x=logsoftmax(np.arange(24).reshape(6,4)/10);a=[1,2];b=[2,2];L,G=ctc_loss_gradient(x,a);l,g=mixed_sequence_gradient(x,a,a)
  self.assertAlmostEqual(l,L/len(a));np.testing.assert_array_equal(g,G/len(a))
  l,g=mixed_sequence_gradient(x,a,b,1.);L,G=ctc_loss_gradient(x,b);self.assertAlmostEqual(l,L/len(b));np.testing.assert_array_equal(g,G/len(b))
 def test_reject(self):
  x=logsoftmax(np.zeros((4,3)))
  with self.assertRaises(ValueError):mixed_sequence_gradient(x,[1],[2],1.1)
  with self.assertRaises(ValueError):mixed_sequence_gradient(x,[1],[2,2,2])
if __name__=='__main__':unittest.main()
