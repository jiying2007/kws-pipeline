import unittest
import numpy as np
from rowwise_int8 import quantize_rows,matmul_rows,complete_conv_ticks
class RowwiseInt8Tests(unittest.TestCase):
 def test_prefix(self):
  rng=np.random.default_rng(12);x=rng.normal(size=(2,7,5)).astype(np.float32);x[:,5:]*=100;w=rng.integers(-127,128,size=(5,3),dtype=np.int8);q,s=quantize_rows(x);a,b=quantize_rows(x[:,:5]);np.testing.assert_equal(q[:,:5],a);np.testing.assert_equal(s[:,:5],b);np.testing.assert_equal(matmul_rows(x,w,.01)[:,:5],matmul_rows(x[:,:5],w,.01))
 def test_zero_and_error(self):
  q,s=quantize_rows(np.zeros((2,4)));np.testing.assert_equal(q,128);self.assertTrue(np.all(s>0));x=np.array([[.1,-.4,.6]],np.float32);q,s=quantize_rows(x);np.testing.assert_array_less(abs((q.astype(float)-128)*s-x),np.broadcast_to(s/2+1e-6,x.shape))
 def test_clock(self):
  self.assertEqual([complete_conv_ticks(n)for n in (2519,2520,2839,2840)],[0,1,1,2]);self.assertEqual(complete_conv_ticks(5120),9)
if __name__=='__main__':unittest.main()
