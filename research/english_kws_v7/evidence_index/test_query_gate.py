import unittest,numpy as np
from query_gate import gate_features
class QueryGateTests(unittest.TestCase):
 def test_shape_and_order(self):
  x=np.full((8,7),-8.);x[0,1]=x[2,2]=x[4,3]=x[6,4]=0
  a=gate_features(x,[1,2,3,4],lambda a,q:.01);b=gate_features(x,[4,3,2,1],lambda a,q:.01)
  self.assertEqual(a.shape,(10,));self.assertGreater(a[3],b[3]);self.assertTrue(np.isfinite(a).all())
 def test_reject(self):
  with self.assertRaises(ValueError):gate_features(np.ones((3,4)),[1],lambda a,q:0.)
if __name__=='__main__':unittest.main()
