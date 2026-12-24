import unittest
import numpy as np
from consonant_cues import consonant_cues
class CueTests(unittest.TestCase):
    def test_scale_invariance_and_window(self):
        x=np.random.default_rng(3).normal(size=1600);a=consonant_cues(x,16000,.05);b=consonant_cues(x*2,16000,.05)
        for z,q in zip(a,b):
            for k in z: self.assertAlmostEqual(z[k],q[k],places=10)
        self.assertEqual([z['offset_ms'] for z in a],[-10,0,10])
        self.assertIsNone(consonant_cues(x,16000,0.))
    def test_invalid(self):
        for x,sr,c in [(np.zeros(800),16000,.02),(np.ones(800),8000,.02),(np.ones(800),16000,float('nan'))]:
            with self.assertRaises(ValueError):consonant_cues(x,sr,c)
if __name__=='__main__':unittest.main()
