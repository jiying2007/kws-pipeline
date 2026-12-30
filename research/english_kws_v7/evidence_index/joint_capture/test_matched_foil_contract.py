import unittest
from matched_foil_contract import validate_triplet,audit_exact
class FoilContract(unittest.TestCase):
 def test_exact(self):
  self.assertEqual(audit_exact([(1,2,3),(4,2,3)],(1,2,3),(4,2,3),(5,2,3),{4:'stop',5:'stop'}),(0,1))
 def test_wrong_manner(self):
  with self.assertRaises(ValueError):validate_triplet((1,2),(4,2),(5,2),{4:'stop',5:'fricative'})
 def test_position(self):
  with self.assertRaises(ValueError):validate_triplet((1,2),(4,2),(1,5),{4:'stop',5:'stop'})
 def test_projection_invalid(self):
  with self.assertRaises(ValueError):audit_exact([(4,3,2)],(1,2),(4,2),(5,2),{4:'stop',5:'stop'})
 def test_duplicate(self):
  with self.assertRaises(ValueError):validate_triplet((1,2),(4,2),(4,2),{4:'stop'})
if __name__=='__main__':unittest.main()
