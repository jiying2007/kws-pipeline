import unittest
import numpy as np
from representation_probe import *
class RepresentationProbeTests(unittest.TestCase):
    def test_missing_window(self):
        self.assertIsNone(trajectory(np.ones((3,2)),[1,2,3],10,20,4))
        self.assertEqual(trajectory(np.arange(6).reshape(3,2),[1,2,3],1,3,4).shape,(4,2))
    def test_dtw(self):
        a=np.array([[[1.,0.],[0.,1.],[1.,0.]]]);b=a.copy()
        self.assertAlmostEqual(batch_dtw(a,b)[0],0)
        self.assertGreater(batch_dtw(a,-b)[0],0)
    def test_dev_cutoff_miss(self):
        v=np.arange(100,dtype=float);c=negative_cutoff(v,.05)
        self.assertEqual(int((v<c).sum()),5)
        self.assertEqual(negative_cutoff(np.full(10,np.inf)),-np.inf)
    def test_ridge(self):
        a=np.array([[1.,0.],[0.,1.],[-1.,-1.]])
        p=ridge3(a,[0,1,2]);np.testing.assert_array_equal(np.argmax(ridge_predict(a,p),1),[0,1,2])
if __name__=='__main__':unittest.main()
