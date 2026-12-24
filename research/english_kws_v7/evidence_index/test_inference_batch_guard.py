import unittest
from inference_batch_guard import parity_pass,safe_batch_size
def row(n,error=0,greedy=True,length=True):
    return dict(feat=n,max_abs=error,same_greedy=greedy,same_length=length)
class TestBatchGuard(unittest.TestCase):
    def test_mixed(self):
        self.assertEqual(safe_batch_size([row(10),row(20,1e-5)],8),8)
        self.assertEqual(safe_batch_size([row(10),row(20,6.0)],8),1)
    def test_no_evidence(self):
        self.assertEqual(safe_batch_size([],8),1)
        self.assertEqual(safe_batch_size([row(10),row(10)],8),1)
    def test_bad(self):
        for z in (row(10,float("nan")),row(10,0,False),row(10,0,length=False),row(10,-1),row(10,None)):
            self.assertFalse(parity_pass([z]))
    def test_invalid(self):
        with self.assertRaises(ValueError):safe_batch_size([],0)
        with self.assertRaises(ValueError):parity_pass([],tolerance=-1)
if __name__=="__main__":unittest.main()
