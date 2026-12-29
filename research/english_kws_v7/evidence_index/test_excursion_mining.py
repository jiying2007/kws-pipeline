import unittest,numpy as np
from excursion_mining import excursions,select_excursion_first
class ExcursionMiningTest(unittest.TestCase):
 def test_clock_gaps(self):
  self.assertEqual(excursions([0,1,3,4,5,6],[1,1,1,0,1,1]),[[0,1],[2],[4,5]])
 def test_first_distinct_and_equal_quota(self):
  t=np.array([0,1,2,3,4,5,6,7]);b=np.array([1,1,1,0,0,1,1,0],bool);v=np.array([10,11,12,9,8,1,2,0]);self.assertEqual(select_excursion_first(t,v,b,2).tolist(),[2,6]);x=select_excursion_first(t,v,b,5);self.assertEqual(len(set(x)),5);self.assertTrue({2,6}.issubset(x))
 def test_empty_and_invalid(self):
  self.assertEqual(len(select_excursion_first([],[],[],0)),0)
  with self.assertRaises(ValueError):select_excursion_first([1,1],[0,1],[1,1],1)
