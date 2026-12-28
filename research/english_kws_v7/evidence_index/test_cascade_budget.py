import unittest
from cascade_budget import SampleBudget,wanted,service_queue,RisingGate
class CascadeBudgetTests(unittest.TestCase):
    def test_bounded_carry(self):
        b=SampleBudget(1,2,1,16000);times=list(range(1600,160001,1600));hits=[t for t in times if b.tick(t,True)]
        self.assertEqual(hits,[1600,33600,65600,97600,129600]);self.assertLessEqual(len(hits),1+times[-1]/32000)
    def test_non_oracle_and_burst(self):
        b=SampleBudget(1,1,2,16000)
        self.assertTrue(b.tick(100,True));self.assertTrue(b.tick(200,True));self.assertFalse(b.tick(300,True));self.assertTrue(b.tick(16100,True))
        self.assertFalse(wanted([0,0],0));self.assertTrue(wanted([.1,0],.1))
        with self.assertRaises(ValueError):b.tick(16100,False)
        with self.assertRaises(ValueError):wanted([float('nan')],0)
    def test_rise(self):
        g=RisingGate(.01,2)
        self.assertEqual(g.step('a',[.001,.02]),(False,True))
        self.assertEqual(g.step('a',[.04,.021]),(True,False))
        self.assertEqual(g.step('a',[.04,.021]),(False,False))
        self.assertEqual(g.step('b',[.04,.021]),(True,True))
        with self.assertRaises(ValueError):g.step('b',[.05])
    def test_serial(self):
        self.assertEqual(service_queue([1600,3200,4800],[150,60,10]),[150,110,20])
        with self.assertRaises(ValueError):service_queue([1600,1600],[1,1])
if __name__=='__main__':unittest.main()
