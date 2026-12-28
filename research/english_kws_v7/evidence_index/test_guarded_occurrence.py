import unittest,numpy as np
from guarded_occurrence import runs,blank_invalid,segment_probability,geometric
class GuardedOccurrenceTests(unittest.TestCase):
 def test_support(self):
  self.assertEqual(runs(np.array([1,1,0,1,0],bool)),[(0,2),(3,4)])
  self.assertEqual(runs(np.zeros(0,bool)),[])
  with self.assertRaises(ValueError):runs([1,0])
 def test_mask_and_gap(self):
  x=np.arange(12,dtype=float).reshape(4,3);v=np.array([1,0,1,1],bool)
  y=blank_invalid(x,v);np.testing.assert_equal(y[v],x[v]);np.testing.assert_equal(y[1],[0,-100,-100])
  class R:
   def probability(self,p,q):return len(p)/4
  self.assertEqual(segment_probability(R(),x,v,(1,2)),.5)
  self.assertEqual(segment_probability(R(),x,np.zeros(4,bool),(1,)),0)
 def test_fuse(self):
  self.assertAlmostEqual(geometric(.25,1),.5)
  with self.assertRaises(ValueError):geometric(1.01,1)
if __name__=='__main__':unittest.main()
