import unittest
import numpy as np
from teacher_clock_contract import overlap_pool,project_span
class TestTeacherClockContract(unittest.TestCase):
 def test_overlap_exact(self):
  p=np.eye(4);out=overlap_pool(p,1)
  # teacher supports [0,400], [320,720], [640,1040], [960,1360]
  np.testing.assert_allclose(out[0],[400/1040,400/1040,240/1040,0])
 def test_span_and_expansion(self):
  lo,hi,k=project_span(5,8,20,7,pad_ticks=0);self.assertEqual(hi-lo,7);self.assertGreater(k,0);self.assertGreaterEqual(lo,0)
  with self.assertRaises(ValueError):project_span(0,1,2,3)
 def test_invalid(self):
  with self.assertRaises(ValueError):overlap_pool(np.ones((2,2)),2)
if __name__=='__main__':unittest.main()
