import unittest
import numpy as np
from phone_identity_anchor import anchored_phone_scores,anchor_backward
class TestPhoneIdentityAnchor(unittest.TestCase):
    def test_gradient_shift(self):
        rng=np.random.default_rng(910);z=rng.normal(size=(4,5));ids=[0,1,3,0];a,c=anchored_phone_scores(z,ids);g=rng.normal(size=a.shape);d=anchor_backward(g,c);v=[]
        for i in range(z.size):
            e=np.eye(z.size)[i].reshape(z.shape)*1e-5;v.append(np.sum(g*(anchored_phone_scores(z+e,ids)[0]-anchored_phone_scores(z-e,ids)[0]))/2e-5)
        np.testing.assert_allclose(d,np.array(v).reshape(z.shape),atol=1e-8);np.testing.assert_allclose(d.sum(1),0,atol=1e-12);np.testing.assert_allclose(a,anchored_phone_scores(z+7,ids)[0],atol=1e-12)
    def test_identity_and_blank(self):
        z=np.array([[5,0,0],[0,5,0]],float);a,c=anchored_phone_scores(z,[0,1,2,0]);self.assertGreater(a[0,0],0);self.assertGreater(a[1,1],0);self.assertLess(a[1,2],.01);self.assertLess(a[1,0],0)
