import unittest,numpy as np
from projected_occurrence_table import projected_destination
class ProjectedOccurrenceTableTests(unittest.TestCase):
 def test_delete(self):
  q=(1,1);m=((),(1,),(),(2,),(1,1));x=projected_destination(q,m)
  self.assertEqual(x[1,1],1);self.assertEqual(x[0,3],2);self.assertEqual(x[1,0],2)
 def test_overlap(self):
  q=(1,2,1);m=((),(1,),(2,),(2,1));x=projected_destination(q,m);self.assertEqual(x[1,2],3);self.assertEqual(x[2,1],0)
 def test_invalid(self):
  with self.assertRaises(ValueError):projected_destination([], ((),(1,)))
if __name__=='__main__':unittest.main()
