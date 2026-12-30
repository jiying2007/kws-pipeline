import unittest
import numpy as np
from paired_metrics import fit_gate,paired_counts
class TestPaired(unittest.TestCase):
    def test_near_budget(self):
        p=list(range(20));t,r=fit_gate(-1,p);self.assertEqual(r['allowed_5pct'],1);self.assertEqual(sum(x>=t for x in p),1)
    def test_ties(self):
        t,_=fit_gate(2,[3]*20);self.assertGreater(t,3)
    def test_unrelated_dominates(self):
        t,_=fit_gate(9,[1,2,3]);self.assertGreater(t,9)
    def test_nonfinite(self):
        with self.assertRaises(ValueError):fit_gate(0,[float('nan')])
    def test_paired(self):
        self.assertEqual(paired_counts(dict(a=1,b=1,c=0,d=0),dict(a=1,b=0,c=1,d=0)),dict(retained=1,lost=1,gained=1,neither=1))
    def test_unmatched(self):
        with self.assertRaises(ValueError):paired_counts({'a':1},{'b':1})
if __name__=='__main__':unittest.main()
