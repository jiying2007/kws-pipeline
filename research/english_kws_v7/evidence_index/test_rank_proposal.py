import unittest
import numpy as np
from rank_proposal import candidate_features,group_loss,fit_rank,ranked_blocks
class TestRankProposal(unittest.TestCase):
    def test_gradient(self):
        r=np.random.default_rng(2);g=[(r.normal(size=(7,4)),np.array([1,0,1,0,0,0,0],bool))];w=r.normal(size=4);_,d=group_loss(w,g)
        for i in range(4):
            a=w.copy();b=w.copy();a[i]+=1e-6;b[i]-=1e-6;self.assertAlmostEqual((group_loss(a,g)[0]-group_loss(b,g)[0])/2e-6,d[i],places=6)
    def test_candidate_no_future(self):
        d=np.full((8,8,2),np.inf);d[5,3]=[.1,.2];tm=np.arange(8)*640+880;x=(np.arange(6000)%100).astype(np.int16);F,C=candidate_features(d,tm,x,[1600,1800]);z=x.copy();z[tm[5]:]=30000
        f,c=candidate_features(d,tm,z,[1600,1800]);np.testing.assert_allclose(F,f);np.testing.assert_equal(C,c)
    def test_budget_and_learn(self):
        F=np.array([[2.],[1.],[-1.],[-2.]]);pos=np.array([1,1,0,0],bool);w,l=fit_rank([(F,pos)])
        self.assertTrue(l[-1]<l[0]);coords=np.array([[3,2,0],[3,2,1],[5,3,0],[5,3,1]])
        p=ranked_blocks(F,coords,w,np.zeros(1),np.ones(1),8);self.assertEqual(len(p),2);self.assertEqual([o[3]for o in p],[3,7]);self.assertEqual(p[0][:3],(1,3,0))
if __name__=='__main__':unittest.main()
