import unittest
from marks import map_spans
class T(unittest.TestCase):
 def test_exact(self):
  self.assertEqual(map_spans([2,1,3],[(0,1),(1,3)],256,2,3,1536,1024),[[0,341],[341,1024]])
 def test_invalid(self):
  for d in ([1.5,4.5],[-1,7],[0,float('nan')],[1,1]):
   with self.assertRaises(ValueError):map_spans(d,[(0,1)],256,2,3,1536,1024)
  with self.assertRaises(ValueError):map_spans([2,1,3],[(0,4)],256,2,3,1536,1024)
 def test_resample_rounding(self):
  self.assertEqual(map_spans([1],[(0,1)],256,320,441,256,186),[[0,186]])
if __name__=='__main__':unittest.main()
