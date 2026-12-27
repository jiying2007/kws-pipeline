import unittest
import numpy as np
from phase_local_evidence import select_interval,phase_consensus
class PhaseLocalEvidenceTest(unittest.TestCase):
    def test_no_frame_is_not_rejection(self):
        p=np.log(np.array([[.2,.7,.1],[.5,.1,.4]]))
        a=select_interval(p,[100,700],200,500,1,2)
        self.assertIsNone(a['strict']);self.assertEqual(a['frames'],0)
        b=select_interval(p,[100,700],50,150,1,2);self.assertTrue(b['strict'])
    def test_fixed_phase_denominator(self):
        self.assertEqual(phase_consensus([{'strict':True},{'strict':None},{'strict':False},{'strict':True}],'strict',3),
                         dict(eligible=True,observed=3,supported=2,passes=False))
        self.assertEqual(phase_consensus([{'strict':True},{'strict':None}],'strict',2),
                         dict(eligible=False,observed=1,supported=1,passes=False))
    def test_shift_equivalence(self):
        p=np.log(np.array([[.1,.7,.2],[.2,.2,.6]]))
        self.assertEqual(select_interval(p,[220,860],200,500,1,2),select_interval(p,[400,1040],380,680,1,2))
if __name__=='__main__':unittest.main()
