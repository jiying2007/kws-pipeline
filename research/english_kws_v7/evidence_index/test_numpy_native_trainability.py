import itertools, unittest
import numpy as np
from numpy_native_trainability import ctc_loss_gradient,logsoftmax,greedy,NativeNumpy,pack_trimmed_clock
class TestNative(unittest.TestCase):
    def test_ctc_enumeration_and_gradient(self):
        x=np.random.default_rng(4).normal(size=(4,3))
        p=logsoftmax(x)
        for y in ([1,1],[1,2],[2]):
            loss,g=ctc_loss_gradient(p,y)
            mass=sum(np.exp(sum(p[t,k] for t,k in enumerate(a))) for a in itertools.product(range(3),repeat=4) if greedy(np.eye(3)[list(a)])==y)
            self.assertAlmostEqual(np.exp(-loss),mass,places=12)
            for t,k in itertools.product(range(4),range(3)):
                q=x.copy();q[t,k]+=1e-5
                z=x.copy();z[t,k]-=1e-5
                self.assertAlmostEqual(g[t,k],(ctc_loss_gradient(logsoftmax(q),y)[0]-ctc_loss_gradient(logsoftmax(z),y)[0])/2e-5,places=7)
        with self.assertRaises(ValueError):ctc_loss_gradient(p[:2],[1,1])
    def test_clock_control(self):
        x=np.arange(3*160,dtype=float).reshape(3,160)
        a=pack_trimmed_clock(x,4);b=pack_trimmed_clock(x,2)
        np.testing.assert_array_equal(a,x[:-1])
        np.testing.assert_array_equal(b[1::2],a)
        np.testing.assert_array_equal(b[0,:80],0)
        np.testing.assert_array_equal(b[0,80:],x[0,:80])
        np.testing.assert_array_equal(b[2],np.r_[x[0,80:],x[1,:80]])
        z=x.copy();z[-1]=1e6
        np.testing.assert_array_equal(pack_trimmed_clock(z,2),b)
        with self.assertRaises(ValueError):pack_trimmed_clock(x[:1],2)
    def test_gru_gradient(self):
        r=np.random.default_rng(2);H=3;D=2;C=4
        shapes={'conv.weight':(H,D,3),'conv.bias':(H,),'gru.weight_ih_l0':(3*H,H),'gru.weight_hh_l0':(3*H,H),'gru.bias_ih_l0':(3*H,),'gru.bias_hh_l0':(3*H,),'out.weight':(C,H),'out.bias':(C,)}
        p={k:r.normal(0,.2,s) for k,s in shapes.items()}
        x=r.normal(size=(2,4,D));m=NativeNumpy(p);lp,cache=m.forward(x)
        y=[[1,1],[2,3]]
        d=np.array([ctc_loss_gradient(l,t)[1] for l,t in zip(lp,y)])
        g=m.backward(d,cache)
        def loss():return sum(ctc_loss_gradient(l,t)[0] for l,t in zip(m.forward(x)[0],y))
        for k,v in m.p.items():
            for idx in np.ndindex(v.shape):
                old=v[idx];v[idx]=old+1e-5;a=loss();v[idx]=old-1e-5;b=loss();v[idx]=old
                self.assertAlmostEqual(g[k][idx],(a-b)/2e-5,places=6)
if __name__=='__main__':unittest.main()
