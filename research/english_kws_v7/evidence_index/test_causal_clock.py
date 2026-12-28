import unittest
import numpy as np
from causal_clock import stack_clock,anchor_index,aux_loss
class TestCausalClock(unittest.TestCase):
    def test_exact_old_grid_and_prefix(self):
        r=np.random.default_rng(1);x=r.normal(size=(17,80)).astype(np.float32);a,t=stack_clock(x,40);b,u=stack_clock(x,20);np.testing.assert_array_equal(a,b[1::2]);np.testing.assert_array_equal(t,u[1::2]);c,ct=stack_clock(x[:10],20);np.testing.assert_array_equal(c,b[:len(c)]);self.assertEqual(anchor_index(u,u[2]+1),3)
    def test_aux_gradient(self):
        r=np.random.default_rng(9);h=r.normal(size=(4,3));w=r.normal(size=(3,5));b=r.normal(size=5);y=[0,1,4,2];l,dh,dw,db=aux_loss(h,w,b,y)
        for i in np.ndindex(h.shape):
            a=h.copy();c=h.copy();a[i]+=1e-6;c[i]-=1e-6;self.assertAlmostEqual((aux_loss(a,w,b,y)[0]-aux_loss(c,w,b,y)[0])/2e-6,dh[i],places=6)
        for i in np.ndindex(w.shape):
            a=w.copy();c=w.copy();a[i]+=1e-6;c[i]-=1e-6;self.assertAlmostEqual((aux_loss(h,a,b,y)[0]-aux_loss(h,c,b,y)[0])/2e-6,dw[i],places=6)
if __name__=='__main__':unittest.main()
