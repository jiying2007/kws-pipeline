import unittest
from local_anchor import unique_matches,supported_slot
class T(unittest.TestCase):
 def test_unique(self):
  self.assertEqual(unique_matches(list('abc'),list('axbc')),[0,2,3])
  self.assertEqual(unique_matches(list('aab'),list('ab')),[None,None,1])
 def test_slot(self):
  self.assertEqual(supported_slot(list('xabcd'),list('yabcd'),2,3),(2,3))
  self.assertIsNone(supported_slot(list('abc'),list('axc'),1,2))
  self.assertIsNone(supported_slot(list('abc'),list('xbc'),1,2))
if __name__=='__main__':unittest.main()
