import unittest,numpy as np
from fixed_receptive_tile import tile_for_row
class FixedReceptiveTileTests(unittest.TestCase):
 def test_first(self):
  a=np.arange(80*50,dtype=np.float32).reshape(-1,80);x,j=tile_for_row(a,0,2520);self.assertEqual(j,0);np.testing.assert_array_equal(x[0,:15],a[:15]);self.assertFalse(x[0,15:].any())
 def test_interior(self):
  a=np.arange(80*50,dtype=np.float32).reshape(-1,80);x,j=tile_for_row(a,7,4760);self.assertEqual(j,3);np.testing.assert_array_equal(x[0],a[8:29]);a[29:]+=100000;np.testing.assert_array_equal(tile_for_row(a,7,4760)[0],x)
 def test_reject(self):
  with self.assertRaises(ValueError):tile_for_row(np.ones((21,80)),0,2519)
  with self.assertRaises(ValueError):tile_for_row(np.ones((14,80)),0,2520)
if __name__=='__main__':unittest.main()
