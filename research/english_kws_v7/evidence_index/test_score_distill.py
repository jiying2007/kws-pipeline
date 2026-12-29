import unittest
import numpy as np
from score_distill import margin_targets,distance_distill,physical_window
class TestCausalIntervalScoreDistill(unittest.TestCase):
    def test_exact_cutoff_and_order(self):
        z=margin_targets([0,.2,.4,2],.4,.08);np.testing.assert_allclose(z,[0,.04,.08,.4]);self.assertTrue(z[1]<.08<z[3])
    def test_grad(self):
        rng=np.random.default_rng(17);z=rng.normal(size=(5,4));p=[[0,2],[1,3],[0,4],[1,4]];y=[1,1,0,0];t=[.06,.02,.6,.5]
        l,g=distance_distill(z,p,t,y)
        for ix in np.ndindex(z.shape):
            a=z.copy();a[ix]+=1e-6;b=z.copy();b[ix]-=1e-6
            d=(distance_distill(a,p,t,y)[0]-distance_distill(b,p,t,y)[0])/2e-6
            self.assertAlmostEqual(d,g[ix],places=6)
    def test_no_future_and_exact_start(self):
        x=(np.arange(10000)%200).astype(np.int16);tm=np.arange(10)*640+880;a,start,end,h=physical_window(x,tm,5,3)
        self.assertEqual((start,end,h),(1280,4080,3200));np.testing.assert_array_equal(a[h:],x[start:end]);z=x.copy();z[end:]=123
        np.testing.assert_array_equal(physical_window(z,tm,5,3)[0],a)
    def test_reject_invalid(self):
        with self.assertRaises(ValueError):margin_targets([np.nan],.4,.1)
        with self.assertRaises(ValueError):physical_window(np.ones(10,np.int16),np.array([880]),0,0)
if __name__=='__main__':unittest.main()
