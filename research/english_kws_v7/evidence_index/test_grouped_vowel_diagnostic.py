import unittest,numpy as np
from grouped_vowel_diagnostic import grouped_path_score,paired_group_margin
from numpy_native_trainability import ctc_loss_gradient,logsoftmax
class GroupedVowelDiagnosticTest(unittest.TestCase):
 def test_singleton_matches_ctc(self):
  x=np.random.default_rng(1).normal(size=(9,6));y=[1,2,3];self.assertAlmostEqual(grouped_path_score(x,y,1,[2]),-ctc_loss_gradient(logsoftmax(x),y)[0]);self.assertEqual(y,[1,2,3])
 def test_disjoint(self):
  x=np.zeros((9,6));self.assertAlmostEqual(paired_group_margin(x,[1,2,3],[1,4,3],1,[2,5],[4]),0,places=8)
  for a,b in [([2,4],[4]),([5],[4])]:
   with self.assertRaises(ValueError):paired_group_margin(x,[1,2,3],[1,4,3],1,a,b)
 def test_direction(self):
  x=np.full((8,6),-10.);x[np.arange(8),[0,1,0,5,0,3,0,0]]=10;self.assertGreater(paired_group_margin(x,[1,2,3],[1,4,3],1,[2,5],[4]),0)
