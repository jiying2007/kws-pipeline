import unittest
from causal_peak_scheduler import PeakScheduler
class PeakSchedulerTests(unittest.TestCase):
    def test_rise(self):
        g=PeakScheduler(.1,2);self.assertEqual(g.step('a',[.1,0]),(True,False));self.assertEqual(g.step('a',[.11,.3]),(False,True));self.assertEqual(g.step('b',[.11,.3]),(True,True))
    def test_peak_waits_current_tick(self):
        g=PeakScheduler(.1,2,'peak',2,.75);self.assertEqual(g.step('a',[.3]),(False,));self.assertEqual(g.step('a',[.5]),(False,));self.assertEqual(g.step('a',[.3]),(True,));g.commit(True,[True]);self.assertEqual(g.step('a',[.2]),(False,))
    def test_retry_bounded(self):
        g=PeakScheduler(.1,2,'retry',2);self.assertEqual(g.step('a',[.4]),(True,));g.commit(False,[True]);self.assertEqual(g.step('a',[.2]),(True,));g.commit(False,[True]);self.assertEqual(g.step('a',[.05]),(True,));g.commit(False,[True]);self.assertEqual(g.step('a',[.04]),(False,))
    def test_flow_reset(self):
        g=PeakScheduler(.1,2,'retry');g.step('a',[.5]);self.assertEqual(g.step('b',[0]),(False,))
    def test_invalid(self):
        with self.assertRaises(ValueError):PeakScheduler(.1,2,'bad')
        g=PeakScheduler(.1,2);g.step('a',[.3])
        with self.assertRaises(ValueError):g.step('a',[float('nan')])
