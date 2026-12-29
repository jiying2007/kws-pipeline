import unittest,numpy as np
from causal_teacher_tick import selected_ticks,merge_other
class CausalTeacherTickTests(unittest.TestCase):
 def test_same_visible_index(self):
  for t,cut in selected_ticks(100,20000):
   self.assertEqual(cut,560+320*t);self.assertEqual((cut-400)//320,t);self.assertEqual(t%4,0);self.assertGreaterEqual(cut,3200);self.assertLessEqual(cut,22560)
 def test_invalid_clock(self):
  with self.assertRaises(ValueError):selected_ticks(10,3200,student_first=800)
 def test_mass(self):
  p=np.arange(1,44,dtype=float);p/=p.sum();q=merge_other(np.log(p[None]))[0]
  np.testing.assert_allclose(np.exp(q[:40]),p[:40]);self.assertAlmostEqual(np.exp(q[-1]),p[40:].sum());self.assertAlmostEqual(np.exp(q).sum(),1.)
