import unittest,numpy as np
from frozen_projection import fit_projection,apply_projection
class FrozenProjectionTests(unittest.TestCase):
 def test_train_only(self):
  r=np.random.default_rng(3);x=r.normal(size=(40,6));m,w,n=fit_projection(x,4);y=apply_projection(x,m,w,n);np.testing.assert_allclose(y.mean(0),0,atol=1e-7);p=apply_projection(x[:4],m,w,n);np.testing.assert_array_equal(p,apply_projection(np.r_[x[:4],x[-4:]*100],m,w,n)[:4])
 def test_padding_and_constant(self):
  x=np.ones((4,2));m,w,n=fit_projection(x,5);y=apply_projection(x,m,w,n);self.assertEqual(y.shape,(4,5));self.assertTrue(np.isfinite(y).all());np.testing.assert_array_equal(y,0)
 def test_invalid(self):
  with self.assertRaises(ValueError):fit_projection(np.array([[np.nan]]))
if __name__=='__main__':unittest.main()
