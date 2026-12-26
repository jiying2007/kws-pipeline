import unittest
from competitive_event_attribution import attribute
class TestCompetitiveEventAttribution(unittest.TestCase):
    def test_reason_partition(self):
        t=list(range(12));a=[-1,-1,1,1,-1,2,2,2,-1,2,-1,-1];b=[0,0,2,2,0,0,0,0,0,0,0,0];g=[-1]*8+[1,-1,-1,-1]
        r=attribute(t,a,b,g,[0,2,5,6,9,20],0)
        self.assertEqual(r['reasons'],['below_blank','rival_wins','rearm_block','positive_no_rise','matched','no_frame'])
    def test_finite(self):
        with self.assertRaises(ValueError):attribute([0],[float('nan')],[0],[0],[0],0)
