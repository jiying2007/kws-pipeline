import unittest,numpy as np
from ctc_position_alignment import viterbi_positions,neutral_onset_interval
from numpy_native_trainability import ctc_loss_gradient,logsoftmax
class CtcPositionAlignmentTest(unittest.TestCase):
 def test_exact_states_and_score(self):
  x=np.full((8,4),-9.);x[np.arange(8),[0,1,1,0,2,0,3,0]]=9;r=viterbi_positions(x,[1,2,3]);self.assertEqual([(q['start'],q['end'])for q in r['positions']],[(1,3),(4,5),(6,7)]);self.assertLessEqual(r['score'],-ctc_loss_gradient(logsoftmax(x),[1,2,3])[0]+1e-10)
 def test_repeat_requires_blank(self):
  x=np.zeros((3,3));r=viterbi_positions(x,[1,1]);self.assertEqual(r['states'].tolist(),[1,2,3])
  with self.assertRaises(ValueError):viterbi_positions(x[:2],[1,1])
 def test_neutral_role_order(self):
  x=np.zeros((5,4));a=viterbi_positions(x,[1,2]);b=viterbi_positions(x,[1,3]);self.assertEqual(neutral_onset_interval(a,b,320,1,1,640),neutral_onset_interval(b,a,320,1,1,640))
