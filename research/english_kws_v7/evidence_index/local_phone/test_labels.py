import unittest,numpy as np
from labels import targets,interval_mask
class T(unittest.TestCase):
 def test_unknown_and_external(self):
  r=dict(mark_offset=3200,raw_samples=6400,samples=12800,marks=[(1000,1500,3),(1500,2000,4)])
  y,v=targets(r,80);self.assertTrue(np.any(v));self.assertTrue(np.any(y[:,39]>0));self.assertTrue(np.any(~v));np.testing.assert_allclose(y[v].sum(1),1)
  # Native gap in raw between known labels and trailing raw end is not blank.
  t=(np.arange(80)+1)*160-640;z=(t>6200)&(t<9000);self.assertFalse(v[z].any());self.assertEqual(float(y[z,39].sum()),0.)
 def test_no_support_for_unqualified(self):
  r=dict(qualified=False,body_marks=[(100,200,0)],qs=[['AA'],['AE']],role=0,mark_offset=3200)
  self.assertFalse(interval_mask(r,80,0).any())
 def test_strict_clock(self):
  r=dict(qualified=True,body_marks=[(100,500,0)],qs=[['AA'],['AE']],role=0,mark_offset=3200)
  a=interval_mask(r,80,0);b=interval_mask(r,80,0,1280);self.assertTrue(a.any());self.assertTrue((~a|b).all())
if __name__=='__main__':unittest.main()
