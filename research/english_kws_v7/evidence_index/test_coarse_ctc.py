import unittest
import numpy as np
from coarse_ctc import coarse_loss,expand_encoder
from numpy_native_trainability import ctc_loss_gradient,logsoftmax,NativeNumpy
class TestCoarseCTC(unittest.TestCase):
    def test_gradient(self):
        rng=np.random.default_rng(2);z=rng.normal(size=(6,5));m=np.array([0,1,1,2,2]);target=[1,3,2]
        l,g=coarse_loss(logsoftmax(z),target,m,ctc_loss_gradient)
        for i in np.ndindex(z.shape):
            a=z.copy();b=z.copy();a[i]+=1e-6;b[i]-=1e-6
            da=(coarse_loss(logsoftmax(a),target,m,ctc_loss_gradient)[0]-coarse_loss(logsoftmax(b),target,m,ctc_loss_gradient)[0])/2e-6
            self.assertAlmostEqual(da,g[i],places=5)
    def test_unreachable(self):
        p=logsoftmax(np.ones((2,4)));self.assertIsNone(coarse_loss(p,[1,2],np.array([0,1,1,2]),ctc_loss_gradient))
    def test_width_exact(self):
        r=np.random.default_rng(1);H=3;D=4;p={'conv.weight':r.normal(size=(H,D,3))*.1,'conv.bias':r.normal(size=H)*.1,'gru.weight_ih_l0':r.normal(size=(3*H,H))*.1,'gru.weight_hh_l0':r.normal(size=(3*H,H))*.1,'gru.bias_ih_l0':r.normal(size=3*H)*.1,'gru.bias_hh_l0':r.normal(size=3*H)*.1,'out.weight':r.normal(size=(5,H))*.1,'out.bias':r.normal(size=5)*.1}
        x=r.normal(size=(2,10,D));a,_=NativeNumpy(p).forward(x);b,_=NativeNumpy(expand_encoder(p,6)).forward(x);np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)
if __name__=='__main__':unittest.main()
