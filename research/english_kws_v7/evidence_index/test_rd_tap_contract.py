import unittest
from rd_tap_contract import conv_geometry,row_count,nominal_row_span,cache_permitted
class Test(unittest.TestCase):
 def test_geometry(self):
  self.assertEqual(conv_geometry([10,3,3,3,3,2,2],[5,2,2,2,2,2,2]),(400,320))
 def test_visible(self):
  self.assertEqual(row_count(399),0);self.assertEqual(row_count(400),1);self.assertEqual(row_count(16000),49);self.assertEqual(nominal_row_span(48),(15360,15760))
 def test_cache(self):
  self.assertFalse(cache_permitted(dict(repeat=0.,padded=.35,mixed=.35,longer_prefix=1.0)))
  self.assertTrue(cache_permitted(dict(repeat=0.,padded=0.,mixed=0.,longer_prefix=0.)))
 def test_missing(self):
  self.assertFalse(cache_permitted(dict(repeat=0.)))
 def test_bad(self):
  with self.assertRaises(ValueError):conv_geometry([10],[])
if __name__=='__main__':unittest.main()
