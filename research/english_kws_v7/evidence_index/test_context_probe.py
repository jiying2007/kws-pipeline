import unittest
import numpy as np
from context_probe import context_twins,event_eligibility
class TestEndpointContextProbe(unittest.TestCase):
    def test_twins_same_current(self):
        x=np.arange(500,dtype=np.int16);a,b=context_twins(x,100,300,200)
        np.testing.assert_array_equal(a[200:],x[100:300]);np.testing.assert_array_equal(a[200:],b[200:]);self.assertFalse(b[:200].any());self.assertTrue(a[:200].any())
    def test_event_eligibility(self):
        t=np.arange(10)*640+880;d=np.full((10,10,2),np.inf);d[6,4]=[.15,.3];d[7,5]=[.05,.04]
        e=event_eligibility(d,t,1280,t[6],.1,0)
        self.assertTrue(e['eligible']);self.assertTrue(e['below']);self.assertTrue(e['rank']);self.assertFalse(e['rank_below']);self.assertAlmostEqual(e['best'],.05)
        self.assertFalse(event_eligibility(d,t,100000,t[6],.1,0)['eligible'])
    def test_reject_invalid(self):
        with self.assertRaises(ValueError):context_twins(np.ones(10),0,6)
if __name__=='__main__':unittest.main()
