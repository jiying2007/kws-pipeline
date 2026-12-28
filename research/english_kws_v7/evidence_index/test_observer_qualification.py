import unittest,numpy as np
from observer_qualification import *
class ObserverQualificationTests(unittest.TestCase):
 def test_permutation(self):
  x=np.array([[0,1,2],[3,0,-2]],np.float32);y,m=permute_blank(x,2)
  self.assertEqual(m,{2:0,0:1,1:2});self.assertEqual(np.argmax(y,1).tolist(),[0,1])
  with self.assertRaises(ValueError):validate_posterior(x,3)
 def test_ctc_repetition(self):
  x=np.log(np.array([[.01,.98,.01],[.98,.01,.01],[.01,.98,.01],[.01,.01,.98]]))
  self.assertTrue(greedy_contains(x,[1,1,2]));self.assertFalse(greedy_contains(x,[1,2,2]))
 def test_calibration(self):
  a=np.array([[.9,.2,.1,.3],[.1,.4,.2,.2],[.1,.2,.3,.4]])
  t=calibrate(a,[0,1,-1]);self.assertGreater(t,.4);self.assertEqual(paired_gate(a,t).sum(),1)
 def test_tie_and_empty(self):
  self.assertEqual(paired_gate([[0.9,0.9]],0).sum(),0)
  with self.assertRaises(ValueError):calibrate([[.1,.2]],[2])
if __name__=='__main__':unittest.main()
