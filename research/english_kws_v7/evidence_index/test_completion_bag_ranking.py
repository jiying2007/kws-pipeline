import unittest
from completion_bag_ranking import bag_max,compare_bags
class TestCompletionBagRanking(unittest.TestCase):
    def test_shift_separation(self):
        a=[1,2];b=[0,3];p=compare_bags(a,b);q=compare_bags([x-5 for x in a],[x-5 for x in b])
        self.assertEqual(p['rank_correct'],q['rank_correct']);self.assertEqual((p['positive_above_blank'],q['positive_above_blank']),(2,0))
    def test_bag_invalid(self):
        self.assertEqual(bag_max([-1,3,2],[0,2]),2)
        with self.assertRaises(ValueError):bag_max([1,2],[0,0])
