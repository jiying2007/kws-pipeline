import unittest,numpy as np
from matched_domain_probe import fit_matched
class MatchedDomainProbeTest(unittest.TestCase):
    def test_four_arms_and_domain_pair(self):
        X=np.array([[1.,-3.],[-1.,-3.],[1.,3.],[-1.,3.]])
        y=np.array([1,-1,1,-1]);g=[0]*4;v=['a','a','b','b'];c=['x']*4
        for mode in ('base','contrast','invariant','joint'):
            mu,sd,w,p,q=fit_matched(X,y,g,v,c,mode);self.assertEqual((p,q),(2,2))
            self.assertTrue(np.all(np.sign(np.c_[(X-mu)/sd,np.ones(4)]@w)==y));self.assertAlmostEqual(w[1],0)
    def test_missing_role_rejected(self):
        with self.assertRaises(ValueError):fit_matched(np.ones((3,2)),[1,-1,1],[0]*3,['a','a','b'],['x']*3,'joint')
if __name__=='__main__':unittest.main()
