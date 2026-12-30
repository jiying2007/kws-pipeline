import unittest,numpy as np
from core import ANC,reference,delay4,spatial_delay
class T(unittest.TestCase):
 def test_fit(self):
  rng=np.random.default_rng(17);x=rng.integers(-20000,20001,(2048,2),dtype=np.int16);a=ANC();w=a.fit(x,1024);np.testing.assert_allclose(w,reference(x,1024),atol=1e-12);self.assertLessEqual(sum(abs(w)),1+1e-12);np.testing.assert_array_equal(a.apply(x,w,.5,1024)[:1024],a.apply(x,w,0.)[:1024])
  y=x.copy();y[1024:]=0;np.testing.assert_array_equal(w,a.fit(y,1024));np.testing.assert_array_equal(a.apply(x,w,.5,1024)[:1024],a.apply(y,w,.5,1024)[:1024])
 def test_identical(self):
  a=ANC();x=np.arange(1024,dtype=np.int16)-512;v=np.stack([x,x],1);np.testing.assert_array_equal(a.fit(v,512),np.zeros(9));np.testing.assert_array_equal(a.apply(v,np.ones(9)/9,1),delay4(x))
 def test_saturation(self):
  a=ANC();x=np.tile([32767,-32768],(32,1)).astype(np.int16);y=a.apply(x,np.array([-1.,0,0,0,0,0,0,0,0]),1);self.assertTrue((y[8:]==32767).all());
  with self.assertRaises(ValueError):a.apply(x,np.ones(9),1.)
if __name__=='__main__':unittest.main()
