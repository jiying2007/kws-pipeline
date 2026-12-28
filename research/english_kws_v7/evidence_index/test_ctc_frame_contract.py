import unittest
from ctc_frame_contract import minimum_ctc_frames,pair_mean_frames
class FrameTest(unittest.TestCase):
    def test_repeats(self):
        self.assertEqual(minimum_ctc_frames([1,1,2,2,2]),8)
        self.assertEqual(minimum_ctc_frames([]),0)
    def test_invalid(self):
        for a in ([0],[1,-2],[True],[1.0]):
            with self.assertRaises(ValueError):minimum_ctc_frames(a)
    def test_odd(self):
        import numpy as np
        x=np.arange(10,dtype=np.float32).reshape(5,2);np.testing.assert_array_equal(pair_mean_frames(x),[[1,2],[5,6],[8,9]])
    def test_even(self):
        import numpy as np
        np.testing.assert_array_equal(pair_mean_frames(np.ones((4,3),dtype=np.float32)),np.ones((2,3)))
    def test_bad_shape(self):
        import numpy as np
        for x in (np.zeros((0,2)),np.zeros(3),np.array([[float('nan')]]),np.array([[1]])):
            with self.assertRaises(ValueError):pair_mean_frames(x)
if __name__=='__main__':unittest.main()
