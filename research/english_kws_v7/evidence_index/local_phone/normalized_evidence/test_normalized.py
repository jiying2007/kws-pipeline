import unittest,torch
from normalized import shadows
class Test(unittest.TestCase):
    def test_zero_equivalent(self):
        torch.manual_seed(12)
        z=torch.randn(9,25,40,dtype=torch.float64)*3
        a=shadows(z,torch.zeros_like(z[...,:39]))
        for m in ('raw','joint','factor'):
            torch.testing.assert_close(a[m][1],a['trunk'][1],atol=1e-9,rtol=0)
    def test_factor_shift_invariant(self):
        torch.manual_seed(23)
        z=torch.randn(5,40,dtype=torch.float64)
        d=torch.randn(5,39,dtype=torch.float64)
        a=shadows(z,d);b=shadows(z,d+1)
        torch.testing.assert_close(a['factor'][1],b['factor'][1],atol=1e-12,rtol=0)
        self.assertTrue(torch.all(b['joint'][1]>a['joint'][1]))
    def test_mass(self):
        z=torch.randn(5,40,dtype=torch.float64)
        d=torch.randn(5,39,dtype=torch.float64)
        a=shadows(z,d)
        for m in ('trunk','joint','factor'):
            torch.testing.assert_close(a[m][0].exp().sum(-1),torch.ones(5,dtype=z.dtype))
        torch.testing.assert_close(a['factor'][0][...,39],a['trunk'][0][...,39],atol=0,rtol=0)
        torch.testing.assert_close(a['factor'][0][...,:39].exp().sum(-1),a['trunk'][0][...,:39].exp().sum(-1),atol=1e-12,rtol=0)
    def test_float32_zero_exact(self):
        torch.manual_seed(323)
        z=torch.randn(32,40,dtype=torch.float32)*7
        a=shadows(z,torch.zeros_like(z[...,:39]))
        for mode in ('raw','joint','factor'):
            self.assertTrue(torch.equal(a[mode][1],a['trunk'][1]))
    def test_uniform_phone_lift(self):
        z=torch.tensor([.2/39]*39+[.8],dtype=torch.float64).log()
        a=shadows(z,torch.ones(39,dtype=z.dtype))
        self.assertGreater(float((a['joint'][1]-a['trunk'][1]).min()),.70)
        torch.testing.assert_close(a['factor'][1],a['trunk'][1],atol=1e-12,rtol=0)
    def test_gradient(self):
        z=torch.randn(2,40,dtype=torch.float64,requires_grad=True)
        d=torch.randn(2,39,dtype=torch.float64,requires_grad=True)
        e=shadows(z,d)['factor'][1];e.mean().backward()
        self.assertTrue(torch.isfinite(z.grad).all() and torch.isfinite(d.grad).all())
        torch.testing.assert_close(d.grad.sum(-1),torch.zeros(2,dtype=z.dtype),atol=1e-12,rtol=0)
if __name__=='__main__':unittest.main()
