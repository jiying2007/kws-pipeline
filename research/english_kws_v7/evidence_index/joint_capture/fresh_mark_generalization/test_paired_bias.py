import unittest
from paired_bias import pair_scores,summarize
class PairBias(unittest.TestCase):
 def test_common_bias_invariant(self):
  a=pair_scores(3,2);b=pair_scores(-.1,-1.1)
  self.assertAlmostEqual(a['delta'],b['delta'])
  self.assertNotEqual(a['midpoint'],b['midpoint'])
 def test_positive_delta_not_complete(self):
  self.assertFalse(pair_scores(3,2)['complete'])
  self.assertTrue(pair_scores(1,-1)['complete'])
 def test_summary(self):
  result=summarize([dict(v=3,b=2,b_vs_all=-1,b_vs_sil=1),dict(v=1,b=-1,b_vs_all=0,b_vs_sil=2)])
  self.assertEqual(result['positive_delta'],2)
  self.assertEqual(result['complete'],1)
  self.assertEqual(result['both_positive'],1)
 def test_nonfinite(self):
  with self.assertRaises(ValueError):pair_scores(float('nan'),1)
if __name__=='__main__':unittest.main()
