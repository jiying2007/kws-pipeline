import unittest,itertools,numpy as np
from phone_state_contrast import endpoint_state,single_phone_rival,state_pair_loss
from numpy_native_trainability import logsoftmax
class TestPhoneState(unittest.TestCase):
    def test_brute_repeated(self):
        p=logsoftmax(np.random.default_rng(13).normal(size=(5,3)))
        m,occ=endpoint_state(p,[1,1]);tot=0;expected=np.zeros_like(occ)
        # state paths 0/1/2: phone, blank, same phone
        for a in itertools.product(range(3),repeat=5):
            if a[0]!=0 or a[-1]!=2 or any(y-x not in (0,1) for x,y in zip(a,a[1:])):continue
            z=np.exp(sum(p[t,0 if s==1 else 1] for t,s in enumerate(a)));tot+=z
            for t,s in enumerate(a):
                if s!=1:expected[t,s//2]+=z
        np.testing.assert_allclose(occ,expected/tot,atol=1e-12);self.assertAlmostEqual(m,np.log(tot))
    def test_paths(self):
        self.assertEqual(single_phone_rival([2,3],[[1,2,3,4],[5,2,3,4]],[[1,2,7,4],[5,2,7,4]]),(1,(2,7)))
        self.assertIsNone(single_phone_rival([2,3],[[1,2,3,4]],[[1,2,7,4],[5,2,7,4]]))
        self.assertIsNone(single_phone_rival([2,3],[[1,2,3,4]],[[1,6,7,4]]))
    def test_grad(self):
        rng=np.random.default_rng(39);x=rng.normal(size=(5,7));w=rng.uniform(size=5);v=rng.normal(size=x.shape)
        f,g=state_pair_loss(logsoftmax(x),w,2,3)
        a=state_pair_loss(logsoftmax(x+1e-5*v),w,2,3)[0];b=state_pair_loss(logsoftmax(x-1e-5*v),w,2,3)[0]
        self.assertAlmostEqual((a-b)/2e-5,float((v*g).sum()),places=8)
        self.assertRaises(ValueError,state_pair_loss,logsoftmax(x),w*0,2,3)
