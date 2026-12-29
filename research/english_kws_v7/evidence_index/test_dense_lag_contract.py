import unittest
from dense_lag_contract import dense_blocks
class DenseLagTests(unittest.TestCase):
 def test_same_visible(self):
  a=dense_blocks(40,10000)
  self.assertTrue(a)
  for cut,teacher,student,n in a:
   self.assertEqual(student-teacher,4);self.assertEqual(n,4)
   self.assertEqual(cut,560+student*320)
   self.assertTrue(all(cut<=560+320*(student+i)for i in range(n)))
 def test_fail_closed(self):
  for args in ((0,4000),(40,0)):
   with self.assertRaises(ValueError):dense_blocks(*args)
  with self.assertRaises(ValueError):dense_blocks(40,10000,lag=2)
