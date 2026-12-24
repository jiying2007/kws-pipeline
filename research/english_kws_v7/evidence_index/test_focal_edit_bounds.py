import unittest
from focal_edit_bounds import focus_match
class FocusTest(unittest.TestCase):
 def test_ambiguity(self):
  a=focus_match([1,1],[1],0);self.assertEqual(a,dict(distance=1,possible=True,forced=False))
  self.assertEqual(focus_match([1,2],[1,2],1),dict(distance=0,possible=True,forced=True))
  self.assertEqual(focus_match([1,2],[1,3],1),dict(distance=1,possible=False,forced=False))
 def test_invalid(self):
  with self.assertRaises(ValueError):focus_match([1],[],1)
if __name__=='__main__':unittest.main()
