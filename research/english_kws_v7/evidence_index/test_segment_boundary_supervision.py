import unittest
import numpy as np
from segment_boundary_supervision import boundary_masks,boundary_graph_loss,positive_boundary_loss
from ordered_segment_graph import graph_loss
class SegmentBoundarySupervisionTest(unittest.TestCase):
 def setUp(self):
  self.z=np.arange(5*3*2,dtype=float).reshape(5,3,2)/23-0.5
  self.z[np.arange(3)[None,:]>np.arange(5)[:,None]]=-np.inf
  self.e=[(0,np.array([1,2])),(1,np.array([4]))]
  self.s=[np.array([0]),np.array([3,4])]
 def test_mask_and_denominator(self):
  ms=boundary_masks(self.z,self.e,self.s);self.assertEqual(int(ms[0].sum()),2)
  v,g=boundary_graph_loss(self.z,self.e,self.s);u,_=graph_loss(self.z,self.e)
  self.assertGreaterEqual(v,u);self.assertTrue(np.isfinite(g).all())
 def test_finite_differences(self):
  for fn in (boundary_graph_loss,positive_boundary_loss):
   v,g=fn(self.z,self.e,self.s)
   for idx in zip(*np.where(np.isfinite(self.z))):
    a=self.z.copy();b=self.z.copy();a[idx]+=1e-5;b[idx]-=1e-5
    self.assertAlmostEqual(g[idx],(fn(a,self.e,self.s)[0]-fn(b,self.e,self.s)[0])/2e-5,places=6)
 def test_reject_impossible_start(self):
  with self.assertRaises(ValueError):boundary_masks(self.z,self.e,[np.array([3]),self.s[1]])
 def test_positive_only_monotonic(self):
  u,g=positive_boundary_loss(self.z,self.e,self.s)
  self.assertLess(g.sum(),0);self.assertTrue(np.all(g<=0))
