import unittest
import numpy as np
from proposal import block_proposals,emit_verified
class TestCausalBlockProposals(unittest.TestCase):
    def test_block_end_and_future_independence(self):
        d=np.full((9,5,2),np.inf);d[4,4,0]=.05;d[5,4,1]=.01;d[7,4,0]=.02;d[8,4,0]=.0
        p=block_proposals(d,4);self.assertEqual(p,[(1,5,1,7,.01),(4,8,0,8,0.)])
        z=d.copy();z[8,4,0]=.9;self.assertEqual(block_proposals(z,4)[0],p[0])
    def test_teacher_role_and_no_overlap(self):
        r=[dict(proposal=[0,4,0,7,.1],teacher_distance=[.3,.1]),dict(proposal=[3,8,1,11,.2],teacher_distance=[.05,.6]),dict(proposal=[5,12,0,15,.1],teacher_distance=[.02,.5])]
        self.assertEqual(emit_verified(r,.2),[(0,4,1,7,.1),(5,12,0,15,.02)])
    def test_reject_bad_order(self):
        with self.assertRaises(ValueError):emit_verified([dict(proposal=[0,4,0,3,.1],teacher_distance=[.2,.1])],.2)
if __name__=='__main__':unittest.main()
