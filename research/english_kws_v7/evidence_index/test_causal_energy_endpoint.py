import unittest
import numpy as np
from causal_energy_endpoint import energy_endpoint
class EnergyEndpointTests(unittest.TestCase):
    def test_drop_and_silence(self):
        s=np.zeros(8000,np.int16);self.assertFalse(energy_endpoint(s))
        s[:6400]=2000;self.assertTrue(energy_endpoint(s))
        s[-1600:]=2000;self.assertFalse(energy_endpoint(s))
    def test_prefix_invariance(self):
        x=np.r_[np.full(6400,2000,np.int16),np.zeros(1600,np.int16)]
        self.assertEqual(energy_endpoint(x),energy_endpoint(np.r_[np.full(10000,32000,np.int16),x]))
    def test_invalid(self):
        with self.assertRaises(ValueError):energy_endpoint(np.zeros(8000))
        with self.assertRaises(ValueError):energy_endpoint(np.zeros(8000,np.int16),drop_ratio=1)
