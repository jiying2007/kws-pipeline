import unittest
import numpy as np
from vowel_tracks import region,formant_candidates
class TestVowelTrack(unittest.TestCase):
    def test_region(self):
        self.assertEqual(region([0,1,1,1,0,1],3),(1,4))
        self.assertIsNone(region([1,1,1,0,1,1,1],3))
        self.assertIsNone(region([0,1,0],2))
    def test_poles(self):
        # Numerical LPC pole fixture, not synthesized audio.
        sr=10000;freq=[500,1700];bw=100
        roots=[z for f in freq for z in [np.exp((-np.pi*bw+2j*np.pi*f)/sr),np.exp((-np.pi*bw-2j*np.pi*f)/sr)]]
        out=formant_candidates(np.poly(roots).real,sr)
        np.testing.assert_allclose([x for x,y in out],freq,atol=1e-8)
        np.testing.assert_allclose([y for x,y in out],[bw]*2,atol=1e-8)
