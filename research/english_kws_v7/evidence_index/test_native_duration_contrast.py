import unittest,numpy as np
from native_duration_contrast import matched_duration_arms,native_span16k,local_margin
class NativeDurationContrastTest(unittest.TestCase):
    def test_matched_duration(self):
        s,l,h=matched_duration_arms(np.array([0,4,9,12]),np.array([0,8,11,14]),1,2)
        np.testing.assert_array_equal(s,[0,5,10,13]);np.testing.assert_array_equal(l-s,[0,2,0,0]);np.testing.assert_array_equal(h-s,[0,0,2,0]);self.assertEqual(l.sum(),h.sum())
    def test_mask_mismatch(self):
        with self.assertRaises(ValueError):matched_duration_arms(np.array([0,4,9,12]),np.array([1,4,9,12]),1,2)
    def test_clock(self):
        self.assertEqual(native_span16k(np.array([0,2,1,5]),2),(3541,3712))
    def test_margin_same_physical_window(self):
        p=np.log(np.array([[.1,.8,.1],[.2,.7,.1],[.1,.1,.8]]))
        x=local_margin(p,np.array([100,500,2000]),(100,500),1,2,tolerance=0)
        self.assertTrue(x[3]); self.assertAlmostEqual(x[0],np.log(8))
        self.assertFalse(local_margin(p,np.array([100,500,2000]),(100,500),2,1,0)[3])
if __name__=='__main__':unittest.main()
