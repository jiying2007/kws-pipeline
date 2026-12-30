import unittest
import numpy as np
from stable_track import exact_ctc,stable_track_scores
class Test(unittest.TestCase):
 def test_cross_talker_counterexample(self):
  a=np.array([[.01,.98,.01],[.98,.01,.01],[.98,.01,.01]])
  b=np.array([[.98,.01,.01],[.98,.01,.01],[.01,.01,.98]])
  s,m=stable_track_scores([a,b],[1,2])
  switched=np.stack([a[0],a[1],b[2]]);unsafe=exact_ctc(switched,[1,2])
  self.assertLess(m,.03);self.assertGreater(unsafe,.9)
  print('stable',s.tolist(),'invalid spliced track',unsafe)
 def test_repeat_token_requires_blank(self):
  self.assertEqual(exact_ctc([[0.,1.],[0.,1.]],[1,1]),0.)
  self.assertEqual(exact_ctc([[0.,1.],[1.,0.],[0.,1.]],[1,1]),1.)
if __name__=='__main__':unittest.main()
