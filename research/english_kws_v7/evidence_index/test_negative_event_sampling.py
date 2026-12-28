import unittest,numpy as np
from negative_event_sampling import select_matched_negatives,frozen_negative_loss
class EventSamplingTests(unittest.TestCase):
 def test_equal_budget_and_distinct_clusters(self):
  z=np.full((7,3,2),-np.inf);z[0,0,0]=8;z[1,0,0]=7;z[1,1,0]=9;z[2,0,0]=6;z[5,0,1]=2
  mask=np.isfinite(z);ev=[(0,0,0,8.),(1,1,0,7.),(2,2,0,6.),(5,5,1,2.)]
  q=select_matched_negatives(z,mask,ev)
  self.assertEqual(q['budget'],2);self.assertEqual(q['event'],[(0,0,0),(5,0,1)])
  self.assertEqual(q['top'],[(1,1,0),(0,0,0)])
 def test_mask_never_mines_positive_event(self):
  z=np.full((3,1,2),-np.inf);z[0,0,0]=4;z[1,0,0]=5;z[2,0,1]=3
  m=np.isfinite(z);m[:2]=False
  q=select_matched_negatives(z,m,[(0,0,0,4.),(1,1,0,5.),(2,2,1,3.)])
  self.assertEqual(q['event'],[(2,0,1)]);self.assertEqual(q['top'],q['event'])
 def test_loss_gradient(self):
  z=np.array([[[.3,-.7],[1.,2.]]]);ix=[(0,0,0),(0,1,1)];loss,g=frozen_negative_loss(z,ix)
  for i in ix:
   x=z.copy();x[i]+=.000001;a=frozen_negative_loss(x,ix)[0];x[i]-=.000002;b=frozen_negative_loss(x,ix)[0]
   self.assertAlmostEqual(g[i],(a-b)/.000002,places=7)
  self.assertEqual(np.count_nonzero(g),2)
 def test_score_mismatch(self):
  z=np.ones((2,1,1))
  with self.assertRaises(ValueError):select_matched_negatives(z,np.ones_like(z,dtype=bool),[(0,0,0,2.)])
