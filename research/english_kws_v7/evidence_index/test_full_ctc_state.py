import unittest,itertools,numpy as np
from full_ctc_state import full_label_states
from numpy_native_trainability import logsoftmax,ctc_loss_gradient
class TestFullCTCState(unittest.TestCase):
 def test_repeat_positions_and_mass(self):
  p=logsoftmax(np.random.default_rng(17).normal(size=(6,3)));y=[1,1];m,o=full_label_states(p,y)
  self.assertAlmostEqual(m,-ctc_loss_gradient(p,y)[0])
  self.assertEqual(o.shape,(6,2));self.assertGreater(o[0,0],0);self.assertEqual(o[0,1],0);self.assertEqual(o[-1,0],0)
  self.assertRaises(ValueError,full_label_states,p[:2],y)
