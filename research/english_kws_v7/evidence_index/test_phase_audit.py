import unittest
import numpy as np
from phase_audit import phased_proposals,strict_stage,legal_event
from proposal import block_proposals,emit_verified
class TestPhaseAudit(unittest.TestCase):
    def test_phase_intervals_and_same_prefix(self):
        x=np.full((12,4,2),np.inf);x[3:,3,:]=np.arange(9)[:,None];p=phased_proposals(x,2)
        self.assertTrue(all(k<=c<=k+3 for a,k,r,c,d in p));self.assertEqual(phased_proposals(x,0),block_proposals(x,4))
    def test_stage_reasons(self):
        tm=np.arange(10)*640+880;rec=[dict(proposal=(2,6,0,7,.1),teacher_distance=[.08,.2])]
        self.assertEqual(strict_stage(rec,emit_verified(rec,.1),tm,1280,tm[6],tm[-1]+1,0,.1),'STRICT_EMIT')
        self.assertEqual(strict_stage(rec,[],tm,1280,tm[6],tm[-1]+1,0,.1),'OVERLAP_SUPPRESSED')
        self.assertEqual(strict_stage(rec,[],tm,1280,tm[6],tm[-1]+1,0,.05),'TEACHER_REJECT')
        self.assertEqual(strict_stage(rec,[],tm,1280,tm[6],tm[-1]+1,1,.1),'TEACHER_WRONG_ROLE')
    def test_legal_rank(self):
        tm=np.arange(8)*640+880;d=np.full((8,8,2),np.inf);d[5,3]=[.1,.2]
        q=legal_event(d,tm,1280,tm[5],tm[-1]+1,0);self.assertEqual(q,{'legal':1,'rank':1})
if __name__=='__main__':unittest.main()
