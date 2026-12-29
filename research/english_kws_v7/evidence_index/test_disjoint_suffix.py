import unittest,math
from disjoint_suffix import exclusive_suffix
class TestDisjoint(unittest.TestCase):
 def test_subset(self):
  self.assertAlmostEqual(exclusive_suffix(.3,.5,[2,3,4],[3,4]),.2)
  self.assertEqual(exclusive_suffix(.4,.4,[2,3],[3]),0.)
 def test_invalid(self):
  for args in [(.5,.2,[2,3],[3]),(.2,.4,[2,3],[2]),(.2,.4,[2,3],[]),(math.nan,.4,[2,3],[3])]:
   with self.assertRaises(ValueError):exclusive_suffix(*args)
 def test_roundoff(self):
  self.assertEqual(exclusive_suffix(.30000000000000004,.3,[1,2],[2]),0.)
if __name__=='__main__':unittest.main()
