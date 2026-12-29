import unittest,numpy as np
from rank_output_fold import fold_output
class RankOutputFoldTests(unittest.TestCase):
 def test_parity_and_base_unchanged(self):
  rng=np.random.default_rng(9);a=rng.normal(size=(7,4)).astype(np.float32);copy=a.copy();b=rng.normal(size=(2,4)).astype(np.float32);c=rng.normal(size=(7,2)).astype(np.float32);x=rng.normal(size=(11,4)).astype(np.float32)
  z=fold_output(a,b,c);np.testing.assert_array_equal(a,copy);np.testing.assert_allclose(x@z.T,x@a.T+(x@b.T)@c.T,atol=3e-6,rtol=3e-6)
 def test_fail_closed(self):
  a=np.ones((7,4),np.float32);b=np.ones((2,4),np.float32);c=np.ones((7,2),np.float32)
  for d,e,f in ((a.astype(float),b,c),(a,b[:,:2],c),(a,b,c[:2]),(a,b,np.full_like(c,np.nan))):
   with self.assertRaises(ValueError):fold_output(d,e,f)
