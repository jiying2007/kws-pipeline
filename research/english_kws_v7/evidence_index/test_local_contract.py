import unittest,numpy as np
from local_contract import *
class T(unittest.TestCase):
 def test_geometry(self):
  a=[(3,1,1,0,0),(1,1,1,0,0),(3,1,1,0,0),(2,2,1,0,0)]
  self.assertEqual(receptive_field(a),(6,2));self.assertEqual(sample_support(6),1312)
  a.extend([(1,1,1,0,0),(3,1,1,0,0),(1,1,1,0,0),(3,1,1,0,0),(1,1,1,0,0)])
  self.assertEqual(receptive_field(a),(14,2));self.assertEqual(sample_support(14),2592)
 def test_isolation(self):
  a=np.array([[-100.,-99.],[30.,-20.]])
  np.testing.assert_array_equal(rowwise_topdb(a)[0],rowwise_topdb(a[:1])[0])
  self.assertNotEqual(np.maximum(a,a.max()-80)[0,0],rowwise_topdb(a)[0,0])
 def test_invalid(self):
  with self.assertRaises(ValueError):receptive_field([(3,1,1,1,0)])
  with self.assertRaises(ValueError):sample_support(0)
  with self.assertRaises(ValueError):rowwise_topdb(np.array([1.]))
if __name__=='__main__':unittest.main()
