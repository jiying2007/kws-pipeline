import unittest
import numpy as np
from enrollment_template_dtw import full_dtw,cosine_cost,competing_template_scores
class EnrollmentTemplateDtwTest(unittest.TestCase):
 def test_zero_path(self):
  c=np.array([[0,1,1],[1,0,0]]);d,n=full_dtw(c);self.assertEqual(d,0);self.assertEqual(n,3)
 def test_no_free_end(self):
  d,n=full_dtw([[0,0,5],[0,0,5]]);self.assertGreater(d,0)
 def test_competition(self):
  r,s,d=competing_template_scores([[.3,.4],[.1,.2],[.05,.6]]);self.assertEqual(r,1); self.assertLess(s,0)
 def test_invalid(self):
  with self.assertRaises(ValueError):full_dtw([[np.inf]])
  c=cosine_cost([[1,0]],[[1,0],[0,1]]);np.testing.assert_allclose(c,[[0,1]])
