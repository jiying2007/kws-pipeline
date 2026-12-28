import unittest
import numpy as np
from numpy_native_trainability import logsoftmax
from ctc_sequence_risk import decode_open,decode_open_batched,edit_distance_bits,edit_distance
class TestBatchedOpen(unittest.TestCase):
    def test_equal_outputs(self):
        rng=np.random.default_rng(582001)
        for z in (rng.normal(size=(4,4)),np.zeros((5,3)),rng.normal(size=(12,7)),rng.normal(size=(20,11))*3):
            p=logsoftmax(z)
            for width in (4,12,24):
                a=decode_open(p,width);b=decode_open_batched(p,width)
                self.assertEqual(a['hypotheses'],b['hypotheses']);self.assertEqual(a['map'],b['map']);self.assertEqual(a['mbr'],b['mbr'])
                np.testing.assert_allclose(a['masses'],b['masses'],atol=1e-12,rtol=0)
                self.assertAlmostEqual(a['covered_log_mass'],b['covered_log_mass'],places=12)
    def test_bit_distance(self):
        import itertools
        words=[x for n in range(5)for x in itertools.product(range(3),repeat=n)]
        for a in words:
            for b in words:self.assertEqual(edit_distance_bits(a,b),edit_distance(a,b))
        rng=np.random.default_rng(8)
        for n in (0,1,31,32,63,64,65,127,128):
            a=rng.integers(0,10,n).tolist();b=rng.integers(0,10,91).tolist()
            self.assertEqual(edit_distance_bits(a,b),edit_distance(a,b))
if __name__=='__main__':unittest.main()
