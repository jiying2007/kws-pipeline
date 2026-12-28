import unittest
import numpy as np
from interval_loss import pair_loss,negative_pairs
class TestContinuousIntervalLoss(unittest.TestCase):
    def test_gradient(self):
        rng=np.random.default_rng(11);z=rng.normal(size=(6,5));p=[[0,2],[1,3],[0,4],[1,5],[0,3]];y=[1,1,0,0,0]
        l,g=pair_loss(z,p,y,.25)
        for ij in np.ndindex(z.shape):
            a=z.copy();a[ij]+=1e-6;b=z.copy();b[ij]-=1e-6
            d=(pair_loss(a,p,y,.25)[0]-pair_loss(b,p,y,.25)[0])/2e-6
            self.assertAlmostEqual(d,g[ij],places=6)
    def test_mask_and_age_matched(self):
        r=np.random.default_rng(1);s=r.uniform(size=(9,5,2));mask=np.zeros((9,5),bool);mask[3:7,2:4]=True;s[0,0,:]=-5
        h,c=negative_pairs(s,mask,5);self.assertEqual(len(h),2)
        for x,y in zip(h,c):
            self.assertEqual(x[1:],y[1:]);self.assertTrue(mask[x[:2]] and mask[y[:2]]);self.assertNotEqual(x,y)
            self.assertEqual(s[x],s[:,:,x[2]][mask].min())
        self.assertEqual((h,c),negative_pairs(s,mask,5))
    def test_unavailable_and_bad_labels(self):
        self.assertEqual(negative_pairs(np.full((4,3,2),np.inf),np.ones((4,3),bool),1),([],[]))
        with self.assertRaises(ValueError):pair_loss(np.ones((2,3)),[[0,1]],[2],.5)
if __name__=='__main__':unittest.main()
