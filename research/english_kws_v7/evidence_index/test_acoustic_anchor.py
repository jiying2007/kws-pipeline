import unittest
import numpy as np
from acoustic_anchor import template_anchor,anchor_window_mask
class TestAcousticAnchor(unittest.TestCase):
    def test_exact_same_view(self):
        r=np.eye(5);c=np.vstack([np.zeros((3,5)),r,np.zeros((4,5))]);a=template_anchor([r,r],[c,c],1,1)
        self.assertEqual(a['fused'][1:],(3,8));self.assertAlmostEqual(a['fused'][0],1)
    def test_deterministic_tie_and_view_validation(self):
        r=np.ones((3,2));c=np.ones((6,2));a=template_anchor([r],[c],1,1)
        self.assertEqual(a['fused'][1:],(0,3))
        with self.assertRaises(ValueError):template_anchor([r,r],[c,c[:2]])
    def test_window_mask(self):
        a=anchor_window_mask(9,7,2,6,0)
        self.assertEqual(np.argwhere(a).tolist(),[[5,3]])
        b=anchor_window_mask(9,7,2,6,1);self.assertEqual(b.sum(),9)
        with self.assertRaises(ValueError):anchor_window_mask(9,7,6,2,0)
if __name__=='__main__':unittest.main()
