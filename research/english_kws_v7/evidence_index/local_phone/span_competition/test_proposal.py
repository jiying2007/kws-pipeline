import unittest,numpy as np
from proposal import *
class Test(unittest.TestCase):
 def test_causal(self):
    z=np.random.default_rng(33).normal(size=(60,40));z-=np.log(np.exp(z).sum(1,keepdims=True));s=np.array([2,6,10]);d=np.array([12,16,20]);a=features(z,s,d,3)
    for i,e in enumerate(s+d):np.testing.assert_allclose(a[i],features(z[:e],s[i:i+1],d[i:i+1],3)[0],atol=1e-6)
 def test_budget(self):
    s=np.array([0,1,2,3,0,1,2,3]);d=np.array([10,10,10,10,15,15,15,15]);r=np.arange(len(s));a=choose(s,d,None,0);b=choose(s,d,r,0)
    np.testing.assert_array_equal(s[a]+d[a],s[b]+d[b]);self.assertEqual(len(a),len(set(s[a]+d[a])))
 def test_mask(self):
    self.assertTrue(near_mask(np.array([5]),np.array([10]),5,15)[0]);self.assertFalse(near_mask(np.array([20]),np.array([10]),5,15)[0])
if __name__=='__main__':unittest.main()
