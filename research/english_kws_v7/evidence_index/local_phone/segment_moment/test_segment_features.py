import unittest,numpy as np,torch
from segment_features import prefix,feature,Head
class Test(unittest.TestCase):
    def test_order(self):
        a=np.array([0,1,2,0.])[:,None];b=a[::-1].copy()
        for m in ('zero','max'):np.testing.assert_allclose(feature(a,prefix(a),0,4,m),feature(b,prefix(b),0,4,m))
        xa=feature(a,prefix(a),0,4,'moment');xb=feature(b,prefix(b),0,4,'moment')
        self.assertGreater(xa[-1],0);self.assertAlmostEqual(xa[-1],-xb[-1])
    def test_exact_prefix(self):
        h=np.random.default_rng(29).normal(size=(80,64));p=prefix(h)
        for a,b in [(0,1),(3,4),(0,10),(8,45),(60,80)]:
            y=h[a:b];n=len(y);t=np.arange(n)-(n-1)/2;m=(y*t[:,None]).mean(0)*2/max(1,n-1)
            expect=np.concatenate([y.mean(0),y.std(0),y[0],y[-1],m]).astype(np.float32)
            np.testing.assert_allclose(feature(h,p,a,b,'moment'),expect,atol=1e-6)
    def test_future(self):
        h=np.random.default_rng(30).normal(size=(40,64));p=prefix(h)
        for m in ('zero','max','moment'):np.testing.assert_array_equal(feature(h,p,5,17,m),feature(h[:17],prefix(h[:17]),5,17,m))
    def test_bad(self):
        h=np.zeros((5,64));p=prefix(h)
        for a,b in [(-1,2),(2,2),(2,7)]:
            with self.assertRaises(ValueError):feature(h,p,a,b,'moment')
    def test_params(self):
        self.assertEqual(sum(p.numel()for p in Head().parameters()),23207)
if __name__=='__main__':unittest.main()
