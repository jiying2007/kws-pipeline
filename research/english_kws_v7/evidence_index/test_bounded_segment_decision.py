import unittest
import numpy as np
from bounded_segment_decision import bounded_emit
from ordered_segment_graph import causal_emit
class BoundedSegmentDecisionTest(unittest.TestCase):
 def test_zero_parity(self):
  z=np.random.default_rng(2).normal(size=(21,4,2));z[np.arange(4)[None,:]>np.arange(21)[:,None]]=-np.inf
  self.assertEqual([x[:4]for x in bounded_emit(z,0)],causal_emit(z))
 def test_actual_decision(self):
  z=np.full((8,2,1),-1.);z[0,1]=-np.inf;z[1,0]=1;z[2,1]=3;z[3,0]=2
  self.assertEqual(bounded_emit(z,2),[(1,2,0,3.,3)])
  self.assertEqual(bounded_emit(z[:3],2),[])
 def test_no_reuse(self):
  z=np.full((7,3,1),-1.);z[np.arange(3)[None,:]>np.arange(7)[:,None]]=-np.inf;z[1,0]=1;z[3,1]=2;z[4,2]=10;z[4,0]=1
  self.assertEqual(bounded_emit(z,2),[(2,3,0,2.,3),(4,4,0,1.,6)])
