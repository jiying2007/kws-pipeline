import unittest,numpy as np
from local_evidence import raw_cues,shared_anchor,local_posterior
class LocalEvidenceTests(unittest.TestCase):
 def test_future_invariance(self):
  r=np.random.default_rng(3);p=r.integers(-20000,20000,8000,dtype=np.int16);q=p.copy();q[4000:]=r.integers(-20000,20000,4000,dtype=np.int16)
  a=raw_cues(p,4000,4000);b=raw_cues(q,4000,4000);np.testing.assert_array_equal(a,b);self.assertEqual(a.shape,(132,))
 def test_shared_anchor(self):
  x=np.full((16,7),-5.);x[:,0]=0.
  for t,k in ((2,1),(4,2),(6,5),(8,4),(10,6)):x[t,k]=8.
  a=shared_anchor(x,(1,2,5,4,6),(1,2,4,6));self.assertIsNotNone(a);self.assertEqual(a['frame'],8)
  self.assertEqual(local_posterior(x,a,5).shape,(50,))
 def test_invalid(self):
  with self.assertRaises(ValueError):shared_anchor(np.zeros((10,7)),(1,2,5),(1,4))
  with self.assertRaises(ValueError):raw_cues(np.ones(100),50,100)
  with self.assertRaises(ValueError):raw_cues(np.ones(100,np.int16),50,101)
if __name__=='__main__':unittest.main()
