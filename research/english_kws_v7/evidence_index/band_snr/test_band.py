import unittest,numpy as np
from band_control import *
class Tests(unittest.TestCase):
 def test_solve(self):
  n=16000;t=np.arange(n)/16000;x=[1000*np.sin(2*np.pi*300*t)+60*np.sin(2*np.pi*3500*t),1000*np.sin(2*np.pi*500*t)+90*np.sin(2*np.pi*4000*t)]
  sl=slice(3200,12800);sp=[(4000,8000),(6000,10000)]
  a,r=make_noise(x,sp,sl,[1328,0],[-5,0])
  for k in ('white5','protected_m5','protected0'):self.assertAlmostEqual(db(pair_broad(x,sl),np.mean(a[k][sl]**2)),5,places=7)
  self.assertAlmostEqual(db(body_power(x,sp),shared_body_power(a['protected0'],sp)),0,places=7)
  self.assertAlmostEqual(db(body_power(x,sp),shared_body_power(a['protected_m5'],sp)),-5,places=7)
  self.assertAlmostEqual(db(body_power(x,sp),shared_body_power(a['white_match0'],sp)),0,places=7)
  self.assertTrue(np.array_equal(a['white5'],make_noise(x,sp,sl,[1328,0],[-5,0])[0]['white5']))
 def test_bad_input(self):
  with self.assertRaises(ValueError):make_noise([np.ones(10)],[(1,8)],slice(0,10),[1],[0])
 def test_quantized(self):
  n=16000;t=np.arange(n)/16000;x=[10000*np.sin(2*np.pi*300*t)+500*np.sin(2*np.pi*3500*t),10000*np.sin(2*np.pi*500*t)+700*np.sin(2*np.pi*4000*t)]
  sp=[(4000,8000),(6000,10000)];sl=slice(3200,12800);a,_=make_noise(x,sp,sl,[9],[0]);xx=[np.rint(v*.5).astype(np.int16)for v in x];yy=[np.rint((v+a['protected0'])*.5).astype(np.int16)for v in x];m=metrics(xx,yy,sp,sl)
  self.assertLess(abs(m['broad_db']-5),.02);self.assertLess(abs(m['high_body_db']),.02)
if __name__=='__main__':unittest.main()
