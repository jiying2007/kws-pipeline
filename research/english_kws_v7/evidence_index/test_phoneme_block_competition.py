import unittest
import numpy as np
from phoneme_block_competition import paths,logmass,position_competition
from numpy_native_trainability import logsoftmax,ctc_loss_gradient
class PhonemeBlockCompetitionTest(unittest.TestCase):
 def test_diphthong_delete(self):
  p=logsoftmax(np.array([[0,4,0,0],[4,0,0,0],[0,0,4,0],[0,0,0,4]],float));b=[[(1,)],[(2,3)]]
  q=position_competition(p,b,[{'sub':[(3,)]},{'mono':[(2,)]}]);self.assertAlmostEqual(q[1]['deletion'],-ctc_loss_gradient(p,[1])[0]);self.assertEqual(paths(b),[(1,2,3)])
  self.assertGreater(q[1]['canonical'],q[1]['deletion'])
 def test_duplicate_variants(self):
  self.assertEqual(paths([[(1,),(1,)],[(2,3),(2,4)]]),[(1,2,3),(1,2,4)])
 def test_impossible_path(self):
  p=logsoftmax(np.zeros((2,3)));self.assertEqual(logmass(p,[[(1,1,1)]]),-np.inf)
  with self.assertRaises(ValueError):paths([[(0,)]])
