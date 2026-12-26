import unittest
import numpy as np
from paired_phone_identity import paired_identity
class TestPairedPhoneIdentity(unittest.TestCase):
    def test_gradient_and_competitor(self):
        rng=np.random.default_rng(910);z=rng.normal(size=(5,4));a=[1,2];b=[1,3]
        for w in (0.,.25):
            l,g,m=paired_identity(z,a,b,w);fd=[]
            for i in range(z.size):
                e=np.eye(z.size)[i].reshape(z.shape)*1e-5;fd.append((paired_identity(z+e,a,b,w)[0]-paired_identity(z-e,a,b,w)[0])/2e-5)
            np.testing.assert_allclose(g,np.array(fd).reshape(z.shape),atol=1e-8)
        x=np.array([[0.,4,-2,-2],[4,-2,-2,-2],[0,-2,4,-2]],float)
        self.assertTrue(paired_identity(x,a,b,.2)[2]['rank'])
    def test_reject_identical(self):
        with self.assertRaises(ValueError):paired_identity(np.zeros((4,3)),[1],[1])
