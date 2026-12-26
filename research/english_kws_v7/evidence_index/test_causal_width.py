import unittest
import numpy as np
from causal_width import widen_conv_gru
from numpy_native_trainability import NativeNumpy

class TestCausalWidth(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(13)
        self.p={k:rng.normal(0,.1,s) for k,s in {
            'conv.weight':(5,7,3),'conv.bias':(5,),
            'gru.weight_ih_l0':(15,5),'gru.weight_hh_l0':(15,5),
            'gru.bias_ih_l0':(15,),'gru.bias_hh_l0':(15,),
            'out.weight':(4,5),'out.bias':(4,)}.items()}
        self.x=rng.normal(size=(3,17,7))
    def test_exact_forward_and_prefix(self):
        a=NativeNumpy(self.p);b=NativeNumpy(widen_conv_gru(self.p,11,19))
        for n in (1,4,17):
            np.testing.assert_allclose(a.forward(self.x[:,:n])[0],b.forward(self.x[:,:n])[0],rtol=1e-12,atol=1e-12)
    def test_trainable_and_deterministic(self):
        q=widen_conv_gru(self.p,11,19);r=widen_conv_gru(self.p,11,19)
        for k in q:np.testing.assert_array_equal(q[k],r[k])
        m=NativeNumpy(q);p,c=m.forward(self.x)
        d=np.exp(p);d[:,:,1]-=1
        g=m.backward(d,c)
        self.assertGreater(np.linalg.norm(g['out.weight'][:,5:]),0)
        m.update(g)
        p,c=m.forward(self.x);d=np.exp(p);d[:,:,1]-=1
        self.assertGreater(np.linalg.norm(m.backward(d,c)['conv.weight'][5:]),0)
    def test_invalid(self):
        for w in (0,5,False,3.5):
            with self.assertRaises(ValueError):widen_conv_gru(self.p,w)
        p=dict(self.p);del p['conv.bias']
        with self.assertRaises(ValueError):widen_conv_gru(p,11)
        p=dict(self.p);p['out.weight']=np.zeros((4,4))
        with self.assertRaises(ValueError):widen_conv_gru(p,11)
if __name__=='__main__':unittest.main()
