import unittest
from clock_contract import *
class Test(unittest.TestCase):
 def test_lengths(self):
  self.assertEqual(expected_length(100),46); self.assertEqual(expected_length(200),96)
  for n in range(9,201):self.assertEqual(validated_length(n,(n-7)//2,1000),(n-7)//2)
  with self.assertRaises(ValueError):validated_length(100,50,96)
 def test_reflect(self):
  self.assertEqual(raw_support(15),(2280,2680));self.assertEqual(right_reflection(15,2560),120);self.assertEqual(right_reflection(15,3200),0)
 def test_singleton(self):
  self.assertEqual(checked_singleton_shape(100,(1,46,127),[46]),46)
  for shape,lengths in [((2,96,127),[46,96]),((1,96,127),[46]),((1,46,126),[46]),((1,46,127),[50])]:
   with self.assertRaises(ValueError):checked_singleton_shape(100,shape,lengths)
 def test_stable(self):
  self.assertEqual(stable_hits([True,False,True,True],[True]*4),2)
  self.assertIsNone(stable_hits([False,False,True],[True]*3));self.assertIsNone(stable_hits([True,True],[True,False]))
if __name__=='__main__':unittest.main()
