import unittest
import numpy as np
from free_label_slots import project,slots,ranks
def post(seq):
 x=np.full((len(seq),43),-12.);x[np.arange(len(seq)),seq]=0.
 return x-np.logaddexp.reduce(x,axis=1,keepdims=True)
class FreeLabelSlotTests(unittest.TestCase):
 def test_exact_disjoint(self):
  x=post([0,1,1,0,2,0,5,0]);r=slots(x,[1,2,5],8,3000)
  self.assertEqual([k for k,*_ in r],[1,2,5])
  self.assertTrue(all(a[2]<=b[1] for a,b in zip(r,r[1:])))
  self.assertIsNone(slots(x,[1,5],8,3000))
  self.assertIsNone(slots(x,[3,1,2,5],8,3000))
 def test_repeat_requires_blank(self):
  self.assertIsNone(slots(post([0,1,1,0]),[1,1],4,2000))
  self.assertIsNotNone(slots(post([0,1,0,1,0]),[1,1],5,2200))
 def test_clock(self):
  with self.assertRaises(ValueError):slots(post([0,1,0]),[1],3,900)
 def test_blank_and_other(self):
  x=post([0,2,40,41]);r=ranks(x,[(1,0,4,1)])[0]
  self.assertEqual(r['rank'],41)
  self.assertEqual(r['nonblank_rank'],40)
  self.assertAlmostEqual(float(np.exp(project(x)).sum(1).max()),1)
 def test_high_confidence(self):
  x=np.zeros((4,43));x[1,1]=.01
  self.assertIsNone(slots(x,[1],4,2000))
 def test_ambiguity_pessimistic(self):
  x=np.zeros((2,43));z=ranks(x,[(1,0,2,0)])[0];self.assertEqual(z['rank'],41)
if __name__=='__main__':unittest.main()
