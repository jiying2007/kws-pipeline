import unittest
import numpy as np
from one_to_one_events import match,cooldown
class TestOneToOneEvents(unittest.TestCase):
    def test_cardinality_before_distance(self):
        r=match([80,120],[100,140],20,40)
        self.assertEqual(r['pairs'],[(0,0),(1,1)])
    def test_duplicate_and_tie(self):
        r=match([100,110,120],[108],20,20)
        self.assertEqual(r['pairs'],[(1,0)]);self.assertEqual(r['unmatched_events'],[0,2])
    def test_close_genuine(self):
        self.assertEqual(len(match([100,140],[100,140],10,10)['pairs']),2)
        np.testing.assert_array_equal(cooldown([100,140],50),[0])
    def test_empty_bad(self):
        self.assertEqual(match([],[],0,0)['pairs'],[])
        with self.assertRaises(ValueError):match([2,1],[1],1,1)
