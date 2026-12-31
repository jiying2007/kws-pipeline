import unittest
from reciprocity import paired_scores
class Test(unittest.TestCase):
 def test_complete(self):
  self.assertTrue(paired_scores(dict(score=-1,foil_score=-3),dict(score=-1,foil_score=-3))['complete'])
 def test_bias(self):
  a=paired_scores(dict(score=-1,foil_score=-3),dict(score=-1,foil_score=-3))
  b=paired_scores(dict(score=2,foil_score=-3),dict(score=-1,foil_score=0))
  self.assertEqual(a['delta'],b['delta']);self.assertFalse(b['complete']);self.assertTrue(b['both_A'])
 def test_nonfinite(self):
  with self.assertRaises(ValueError):paired_scores(dict(score=float('nan'),foil_score=0),dict(score=0,foil_score=0))
if __name__=='__main__':unittest.main()
