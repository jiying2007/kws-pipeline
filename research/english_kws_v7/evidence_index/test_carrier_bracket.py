import unittest,numpy as np
from carrier_bracket import anchored_path_cost,normalized_frames,bracket,causal_prefix_onset
class CarrierBracketTest(unittest.TestCase):
    def test_anchored_identical(self):
        x=normalized_frames(np.array([[2,0,1],[0,2,1],[1,0,2]],float))
        z=anchored_path_cost(x,x);self.assertAlmostEqual(z[-1],0)
    def test_nonoverlap(self):
        r=np.random.default_rng(7);a=r.normal(size=(8,12));b=r.normal(size=(12,12));c=r.normal(size=(9,12));x=np.concatenate([a,b,c]);t=200+160*np.arange(len(x))
        q=bracket(x,t,(0,10000),a,c)
        self.assertTrue(q['eligible']);self.assertEqual(q['span'],[int(t[7]+80),int(t[20]-80)])
    def test_short_returns_no_frame(self):
        x=np.ones((3,4));q=bracket(x,[100,260,420],(0,500),x,x)
        self.assertFalse(q['eligible'])
    def test_prefix_invariant(self):
        x=np.r_[np.zeros(160),np.full(320,1000)]
        a=np.r_[x,np.zeros(640)];b=np.r_[x,np.full(640,30000)]
        self.assertEqual(causal_prefix_onset(a[:len(x)]),[160,480])
        self.assertEqual(causal_prefix_onset(a[:len(x)]),causal_prefix_onset(b[:len(x)]))
        self.assertIsNone(causal_prefix_onset(x[:-1]))
if __name__=='__main__':unittest.main()
