import unittest
from native_duration import sample_ranges
class NativeDurationTests(unittest.TestCase):
 def test_spans(self):
  self.assertEqual(sample_ranges([1,0,2,1],[(0,2),(2,3),(3,4)],256,16000,22050,3200,1024),[(3200,3386),(3386,3757),(3757,3943)])
 def test_mismatch(self):
  with self.assertRaises(ValueError):sample_ranges([1,2],[(0,2)],256,16000,22050,3200,767)
 def test_invalid(self):
  for d in ([1.2,3],[-1,2],[float('nan'),2]):
   with self.assertRaises(ValueError):sample_ranges(d,[(0,2)],256,16000,22050,0,768)
if __name__=='__main__':unittest.main()
