import unittest
import numpy as np
from aligned_acoustic_presence import viterbi_batch,proto_features
class AlignedAcousticPresenceTests(unittest.TestCase):
 def test_exact_order_and_repeat(self):
  def x(ids):
   a=np.full((len(ids),5),-20.);a[np.arange(len(ids)),ids]=0;return a
  a=viterbi_batch([x([4,1,1,0,1,2,4]),x([1,2])],(1,1,2))
  self.assertEqual(a[0][0],0.)
  self.assertTrue(a[0][1][0][-1]<a[0][1][1][0]-1)
  self.assertIsNone(a[1])
 def test_frozen_projection(self):
  x=np.full((4,4),-10.);x[np.arange(4),[0,1,2,0]]=0
  p=np.eye(4);h=np.eye(4)[[0,1,2,0]]
  q=proto_features([x],[h],(1,2),1,p,np.array([False,True,True,True]))
  self.assertEqual(q.shape,(1,22));self.assertAlmostEqual(q[0,9],1.)
if __name__=='__main__':unittest.main()
