import unittest,numpy as np
from mix import mask,shifted,split,snr
from bands import redistribute
class Tests(unittest.TestCase):
 def test_complement(self):
  rng=np.random.default_rng(1354);x=rng.integers(-5000,5000,2000,dtype=np.int16);y=(x.astype(np.int32)+rng.integers(-1000,1000,2000)).astype(np.int16)
  m=mask(2000,800,1100,0,40);a,b,_,_=split(x,y,m)
  np.testing.assert_array_equal(a.astype(np.int32)+b.astype(np.int32),x.astype(np.int32)+y.astype(np.int32));np.testing.assert_array_equal(a[m==0],x[m==0]);np.testing.assert_array_equal(b[m==1],x[m==1]);np.testing.assert_array_equal(a[m==1],y[m==1]);np.testing.assert_array_equal(b[m==0],y[m==0])
 def test_sham(self):
  m=mask(3000,1300,1600,80,40);s=shifted(m);self.assertIsNotNone(s);self.assertFalse(np.any(m*s));np.testing.assert_array_equal(m[m>0],s[s>0])
 def test_unsupported(self):
  self.assertIsNone(mask(2000,50,200,0));m=mask(2000,500,1500,0,100);self.assertIsNone(shifted(m))
 def test_band_balance(self):
  t=np.arange(16000)/16000;x=np.rint(1000*np.sin(2*np.pi*400*t)).astype(np.int16);r=np.rint(1000*np.sin(2*np.pi*1000*t)+1000*np.sin(2*np.pi*4000*t)).astype(np.int16);y=x+r
  def pow_(v):
   z=np.fft.rfft(v.astype(float)-x);return abs(z[1000])**2,abs(z[4000])**2
  for high in (True,False):
   z,e,g=redistribute(x,y,high);p,q=pow_(z);a,b=pow_(y);self.assertAlmostEqual(e,1.,places=3);self.assertAlmostEqual((q/b if high else p/a),.16,places=3)
 def test_rail(self):
  x=np.array([32767,0],np.int16);y=np.array([32767,1],np.int16)
  with self.assertRaises(ValueError):split(x,y,np.array([1.,0.]))
if __name__=='__main__':unittest.main()
