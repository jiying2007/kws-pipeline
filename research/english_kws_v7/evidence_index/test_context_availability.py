import unittest
import numpy as np
from context_availability import suffix_reverse,prefix_blocks,safe_before_cut,paired_change
class TestContextAvailability(unittest.TestCase):
 def test_byte_prefix(self):
  a=np.arange(20,dtype=np.int16);b=suffix_reverse(a,7)
  self.assertEqual(a[:7].tobytes(),b[:7].tobytes());self.assertEqual(len(a),len(b))
  np.testing.assert_array_equal(b[7:],a[7:][::-1])
  with self.assertRaises(ValueError):suffix_reverse(a,19)
 def test_block_clock(self):
  self.assertEqual(prefix_blocks(3900,6,2,0),[(0,2,1520),(2,4,2800),(4,6,3900)])
  self.assertEqual(prefix_blocks(3900,6,2,4),[(0,2,3900),(2,4,3900),(4,6,3900)])
 def test_support(self):
  np.testing.assert_array_equal(safe_before_cut([10,20,30],30,10),[True,False,False])
 def test_paired(self):
  a=np.ones((4,3));b=a.copy();b[3]=20
  self.assertEqual(paired_change(a,b,[1,1,1,0])['rmse'],0)
  self.assertGreater(paired_change(a,b,[1,1,1,1])['rmse'],0)
  with self.assertRaises(ValueError):paired_change(a,b,[0,0,0,0])
