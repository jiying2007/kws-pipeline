import unittest
import numpy as np
from causal_query_conditioning import condition,condition_backward
class TestCausalQueryConditioning(unittest.TestCase):
    def test_grad_and_prefix(self):
        rng=np.random.default_rng(896);h=rng.normal(size=(4,3));a=rng.normal(size=(3,2));b=rng.normal(size=2);q=rng.normal(size=(3,2));x,c=condition(h,a,b,q);g=rng.normal(size=x.shape);dh=condition_backward(g,c);fd=[]
        for i in range(h.size):
            e=np.eye(h.size)[i].reshape(h.shape)*1e-5;u=condition(h+e,a,b,q)[0];v=condition(h-e,a,b,q)[0];fd.append(np.sum((u-v)*g)/2e-5)
        np.testing.assert_allclose(dh,np.array(fd).reshape(h.shape),atol=1e-8)
        np.testing.assert_array_equal(x[:2],condition(h[:2],a,b,q)[0])
    def test_bad(self):
        with self.assertRaises(ValueError):condition(np.ones((1,3)),np.ones((3,2)),np.zeros(2),np.ones((2,3)))
