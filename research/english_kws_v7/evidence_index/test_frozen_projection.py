import unittest
import numpy as np
from frozen_projection import fit_frozen_projection,transform
class TestFrozenProjection(unittest.TestCase):
    def test_equal_utterance_and_rank(self):
        rng=np.random.default_rng(21);a=rng.normal(size=(4,7));b=rng.normal(size=(19,7))+2
        p=fit_frozen_projection([a,b])
        np.testing.assert_allclose(p['mu'],(a.mean(0)+b.mean(0))/2)
        z=[transform(x,p)for x in (a,b)]
        np.testing.assert_allclose((z[0].mean(0)+z[1].mean(0))/2,0,atol=1e-12)
        q=fit_frozen_projection([a,b],3);x=transform(a,q);self.assertEqual(x.shape,(4,3))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(q['basis'].T@q['basis'],np.eye(3),atol=1e-12)
        # A held observation can be transformed, but never changes fitted state.
        old=q['mu'].copy();transform(np.full((2,7),100.),q);np.testing.assert_array_equal(old,q['mu'])
    def test_invalid(self):
        for x in ([],[np.zeros((0,3))],[np.zeros((2,3)),np.zeros((2,4))],[np.full((2,3),np.nan)]):
            with self.assertRaises(ValueError):fit_frozen_projection(x)
        with self.assertRaises(ValueError):fit_frozen_projection([np.ones((2,3))],4)
if __name__=='__main__':unittest.main()
