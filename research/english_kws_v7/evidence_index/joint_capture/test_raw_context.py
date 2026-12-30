import unittest,numpy as np
from causal_blocks import windows,normalize
from raw_context import raw16
class Tests(unittest.TestCase):
 def test_visible(self):
  p=np.arange(12000,dtype=np.int16);w,c,t=windows(p);v=p.copy();v[t[7]:]*=-1;u,_,_=windows(v);a=raw16(normalize(w[:2]));b=raw16(normalize(u[:2]));self.assertEqual(a.shape,(2,4,1280));self.assertTrue(np.isfinite(a).all());np.testing.assert_array_equal(a,b)
if __name__=='__main__':unittest.main()
