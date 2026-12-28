import unittest
from neutral_anchor_contract import consensus_neighbor_bounds as c
class NeutralAnchorTests(unittest.TestCase):
 def test_distinct_family(self):
  self.assertIsNone(c([('a',[0,0,100]),('a',[0,0,100])]))
  self.assertEqual(c([('a',[0,0,100]),('b',[2,2,102])]),(1,1,101))
 def test_conflicting_or_missing(self):
  self.assertIsNone(c([('a',[0,0,100]),('a',[2,2,102]),('b',[2,2,102])]))
  self.assertIsNone(c([('a',None),('b',[2,2,102])]))
  self.assertIsNone(c([('a',[0,0,100]),('b',[1000,1000,1100])]))
 def test_invalid(self):
  self.assertIsNone(c([('a',[10,9,100]),('b',[0,0,100])]))
  with self.assertRaises(ValueError):c([('a',[1.0,2,3]),('b',[1,2,3])])
