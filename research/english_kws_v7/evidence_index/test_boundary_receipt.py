import unittest
import numpy as np
from boundary_receipt import interior_low_energy,exact_splice
class BoundaryReceiptTests(unittest.TestCase):
    def test_gap_excludes_outer_silence(self):
        x=np.r_[np.zeros(640,np.int16),np.full(640,1000,np.int16),np.zeros(960,np.int16),np.full(640,1000,np.int16),np.zeros(1280,np.int16)]
        self.assertEqual(interior_low_energy(x)['gap_samples'],960)
    def test_silent(self):
        self.assertEqual(interior_low_energy(np.zeros(640,np.int16))['gap_samples'],0)
    def test_exact_splice(self):
        a=np.array([1,-2],np.int16);b=np.array([3,-4],np.int16)
        np.testing.assert_array_equal(exact_splice(a,b,2,1,1),[0,1,-2,0,0,3,-4,0])
        with self.assertRaises(ValueError):exact_splice(a,b,-1)
    def test_invalid(self):
        with self.assertRaises(ValueError):interior_low_energy(np.zeros(10,np.float32))
