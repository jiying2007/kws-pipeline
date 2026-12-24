import unittest
import numpy as np
from feature_style import mix_style
class StyleTests(unittest.TestCase):
    def test_moments(self):
        rng=np.random.default_rng(172)
        x=rng.normal(size=(37,12)).astype(np.float32)
        y=rng.normal(size=(29,12)).astype(np.float32)*2+3
        z=mix_style(x,y,.5)
        self.assertEqual(z.shape,x.shape)
        np.testing.assert_allclose(z.mean(0),.5*(x.mean(0)+y.mean(0)),atol=1e-6)
        np.testing.assert_allclose(z.std(0),.5*(x.std(0)+y.std(0)),atol=1e-6)
        np.testing.assert_allclose((z-z.mean(0))/z.std(0),(x-x.mean(0))/x.std(0),atol=2e-6)
    def test_identity_constant_invalid(self):
        x=np.ones((5,3),np.float32)
        np.testing.assert_array_equal(mix_style(x,x,0),x)
        self.assertTrue(np.isfinite(mix_style(x,x,1)).all())
        for y,w in [(np.ones((4,2)),.5),(x,-1),(np.full_like(x,np.nan),.5)]:
            with self.assertRaises(ValueError):mix_style(x,y,w)
    def test_different_length_valid(self):
        x=np.arange(20).reshape(5,4)
        y=np.arange(8).reshape(2,4)
        self.assertEqual(mix_style(x,y).shape,(5,4))
