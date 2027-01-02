import unittest,numpy as np,torch
from conditioning import floor,features,widen,augment
class Test(unittest.TestCase):
 def test_prefix(self):
    a=np.random.default_rng(1).normal(size=(200,40)).astype(np.float32);np.testing.assert_array_equal(floor(a)[:71],floor(a[:71]));np.testing.assert_array_equal(features(a,0,1,True)[:71],features(a[:71],0,1,True))
 def test_static(self):
    a=np.ones((76,40),np.float32)*-8;np.testing.assert_array_equal(floor(a),a)
 def test_widen(self):
    from train_margin import load_init
    m,*_=load_init();m=m.trunk.eval();x=torch.randn(1,48,40);a=m(x);widen(m);b=m(torch.cat([x,torch.randn_like(x)],-1));torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-5)
 def test_augment(self):
    x=np.random.default_rng(9).integers(-1000,1000,12000,dtype=np.int16)
    for k in ('local','context'):
        a=augment(x,[1,2,3],(3200,8000),k);b=augment(x,[1,2,3],(3200,8000),k);np.testing.assert_array_equal(a,b);self.assertEqual(a.shape,x.shape);self.assertTrue(np.max(abs(a.astype(int)))<=32000)
 def test_control(self):
    x=np.zeros((7,40),np.float32);np.testing.assert_array_equal(features(x,2,3,False)[:,40:],0)
if __name__=='__main__':unittest.main()
