import unittest,numpy as np
from paired_acoustic_control import pair_prefix_body,conditional_intersection
class TestPair(unittest.TestCase):
 def test_exact_tail(self):
  a=np.arange(15,dtype=np.int16);b=np.arange(601,dtype=np.int16);body=np.arange(4171,dtype=np.int16)
  start,z=pair_prefix_body((a,b),body)
  self.assertEqual(start%320,0);self.assertEqual(len(z[0]),len(z[1]));self.assertEqual(len(z[1]),len(z[2]))
  for x in z:self.assertTrue(np.array_equal(x[start:start+len(body)],body))
  self.assertTrue(np.array_equal(z[0][start:],z[1][start:]));self.assertTrue(np.array_equal(z[0][start:],z[2][start:]))
  self.assertTrue(np.array_equal(z[0][start-1280-len(a):start-1280],a));self.assertTrue(np.all(z[2][:start]==0))
 def test_reject_dtype(self):
  with self.assertRaises(ValueError):pair_prefix_body((np.zeros(2),np.zeros(3)),np.zeros(4))
 def test_intersection(self):
  self.assertTrue(conditional_intersection([('a',True),('b',True)]))
  self.assertFalse(conditional_intersection([('a',True),('b',False)]))
  with self.assertRaises(ValueError):conditional_intersection([('a',True),('a',True)])
if __name__=='__main__':unittest.main()
