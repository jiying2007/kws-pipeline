import unittest,numpy as np
from paired_timing import dtw_timing
class TimingTests(unittest.TestCase):
    def test_identity(self):
        a=np.array([[1.,2.],[3.,0.],[0.,4.],[1.,1.]]);t=np.arange(4)*.01
        x,c=dtw_timing(a,a,t,t,.02);self.assertAlmostEqual(x,.02);self.assertAlmostEqual(c,0)
    def test_scale_and_time_offset(self):
        a=np.array([[1.,2.],[3.,0.],[0.,4.],[1.,1.]]);t=np.arange(4)*.01
        x,c=dtw_timing(a,2*a+2,t,t+.2,.02);self.assertAlmostEqual(x,.22);self.assertAlmostEqual(c,0)
    def test_invalid(self):
        a=np.ones((3,2))
        with self.assertRaises(ValueError):dtw_timing(a,a,[0,1,1],[0,1,2],1)
        with self.assertRaises(ValueError):dtw_timing(a,a,[0,1,2],[0,1,2],3)
if __name__=='__main__':unittest.main()
