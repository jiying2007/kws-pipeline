import unittest
import numpy as np
from ctc_occurrence import occurrence_probability
from batched_ctc_literal import batch_mass
class BatchedCTCLiteralTests(unittest.TestCase):
 def test_batch_exact(self):
  rng=np.random.default_rng(42)
  for q in [(1,), (1,1), (2,1,2), (3,4,1,2)]:
   xs=[rng.normal(size=(n,6))for n in (1,2,6,19)]
   np.testing.assert_allclose(batch_mass(xs,q),[occurrence_probability(x,[q])for x in xs],atol=1e-12,rtol=0)
 def test_blank_gap_counterexample(self):
  def path(ids):
   x=np.full((len(ids),4),-100.);x[np.arange(len(ids)),ids]=0
   return x
  # Literal collapse ignores gaps between emissions; strict temporal evidence must be separate.
  p=batch_mass([path([1,2]),path([1]+[0]*50+[2])],(1,2))
  np.testing.assert_allclose(p,[1,1],atol=1e-12)
 def test_invalid(self):
  for xs,q in [([], (1,)),([np.zeros((3,4))],(0,)),([np.zeros((3,4)),np.zeros((2,5))],(1,)),([np.full((1,4),np.nan)],(1,))]:
   with self.assertRaises(ValueError):batch_mass(xs,q)
if __name__=='__main__':unittest.main()
