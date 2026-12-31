import unittest,numpy as np
from prepare import noise
from noise_audit import band
class Tests(unittest.TestCase):
 def test_pair_noise(self):
  n=16000;x=[np.sin(np.arange(n)*.04)*5000,np.sin(np.arange(n)*.07)*7000];sl=slice(3200,12800)
  before=[v.copy()for v in x];a=noise(n,sl,x,[1325002,0,0],'white')
  self.assertTrue(np.array_equal(a,noise(n,sl,x,[1325002,0,0],'white')))
  self.assertFalse(np.array_equal(a,noise(n,sl,x,[1325002,0,1],'white')))
  self.assertAlmostEqual(20*np.log10(np.sqrt(np.mean(np.stack(x)[:,sl]**2))/np.sqrt(np.mean(a[sl]**2))),5.,places=10)
  self.assertTrue(all(np.array_equal(a,b)for a,b in zip(x,before)))
 def test_distinct_spectrum(self):
  n=32000;x=[np.ones(n)*1000,np.ones(n)*1500];sl=slice(3200,n-3200)
  a=noise(n,sl,x,[1,0,0],'white');b=noise(n,sl,x,[1,0,1],'am_high')
  self.assertGreater(band(b)[-1]/band(b).sum(),.75)
  self.assertLess(band(a)[-1]/band(a).sum(),.55)
if __name__=='__main__':unittest.main()
