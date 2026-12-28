import unittest
from paired_odds_decomposition import decompose
class TestOdds(unittest.TestCase):
    def test_bias(self):
        z=decompose(9,-3)
        self.assertEqual(z['discrimination'],3);self.assertEqual(z['bias'],6)
        self.assertTrue(z['ordered']);self.assertTrue(z['bias_limited'])
        self.assertFalse(z['both_correct'])
    def test_reversal(self):
        self.assertFalse(decompose(-5,1)['ordered'])
    def test_swap(self):
        a=decompose(4,-2);b=decompose(-2,4)
        self.assertEqual(a['discrimination'],b['discrimination']);self.assertEqual(a['bias'],-b['bias'])
    def test_missing(self):
        self.assertIsNone(decompose(None,1))
        with self.assertRaises(ValueError):decompose(float("nan"),2)
if __name__=="__main__":unittest.main()
