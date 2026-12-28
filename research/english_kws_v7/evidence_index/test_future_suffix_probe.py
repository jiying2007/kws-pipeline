import unittest
import numpy as np
from future_suffix_probe import variants,pcm_digest,frame_probe
class TestFutureSuffixProbe(unittest.TestCase):
    def test_prefix_length_distribution(self):
        x=np.arange(100,dtype=np.int16);d=-x
        r=variants(x,40,d,50)
        for y in r.values():
            np.testing.assert_array_equal(y[:40],x[:40]);self.assertEqual(y.shape,x.shape)
        np.testing.assert_array_equal(np.sort(r['reverse'][40:]),x[40:])
        self.assertEqual(pcm_digest(r['repeat']),pcm_digest(x))
        np.testing.assert_array_equal(r['matched_context'][40:90],d[50:])
        self.assertFalse(r['matched_context'][90:].any())
    def test_coda_posterior(self):
        p=np.log(np.array([[.1,.2,.7],[.3,.3,.4]]))
        self.assertAlmostEqual(frame_probe(p,[0,1],[1,1])[0],.25)
        with self.assertRaises(ValueError):frame_probe(p,[0],[0])
    def test_fail_closed(self):
        with self.assertRaises(ValueError):variants(np.zeros(5),2)
        with self.assertRaises(ValueError):variants(np.zeros(5,dtype=np.int16),5)
