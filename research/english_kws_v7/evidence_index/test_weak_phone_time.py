import unittest,numpy as np
from weak_phone_time import gaussian_position_weights,uniform_endpoint_centers
class TimeTest(unittest.TestCase):
    def test_mass(self):
        w=gaussian_position_weights([.1,.4,.7],25)
        self.assertEqual(w.shape,(25,3));np.testing.assert_allclose(w.sum(0),np.ones(3),atol=1e-6)
        self.assertTrue(all(np.diff(np.argmax(w,axis=0))>=0))
    def test_uniform(self):
        np.testing.assert_allclose(uniform_endpoint_centers([.1,.2,.7]),[.1,.4,.7])
    def test_finite(self):
        w=gaussian_position_weights([1000.,1001.],3);self.assertTrue(np.isfinite(w).all())
    def test_invalid(self):
        for c,n in (([.2,.1],2),([float('nan')],2),([],2),([.1],0)):
            with self.assertRaises(ValueError):gaussian_position_weights(c,n)
if __name__=='__main__':unittest.main()
