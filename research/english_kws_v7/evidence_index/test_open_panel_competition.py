import unittest,numpy as np
from open_panel_competition import competitive_scores
class OpenPanelCompetitionTests(unittest.TestCase):
 def test_winner_tie(self):
  np.testing.assert_array_equal(competitive_scores([.2,.2,.1],'winner'),[0,0,0])
  np.testing.assert_array_equal(competitive_scores([.2,.3,.1],'winner'),[0,.3,0])
 def test_absolute_joint(self):
  p=np.array([1e-5,2e-5,0]);q=competitive_scores(p,'joint');self.assertTrue(np.all(q<=p));self.assertGreater(q[1],q[0]);self.assertEqual(q[2],0)
 def test_invalid(self):
  with self.assertRaises(ValueError):competitive_scores([.2,float('nan')],'joint')
if __name__=='__main__':unittest.main()
