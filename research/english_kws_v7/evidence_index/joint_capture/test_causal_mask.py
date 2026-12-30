import unittest
import numpy as np
from causal_mask import stft,reconstruct,raw_delay,N,H,F,B,target_mask,features
class Test(unittest.TestCase):
 def test_identity_wall_clock(self):
  for x in [np.arange(3200)/3200,np.random.default_rng(7).normal(size=3200),np.r_[1.,np.zeros(3199)]]:
   z=stft(x)[:,0];out=reconstruct(z,np.ones((len(z),F),np.float32))
   self.assertLess(float(np.max(abs(out-raw_delay(x)))),1e-6)
 def test_prefix_no_future(self):
  rng=np.random.default_rng(8);a=rng.normal(size=3200);b=a.copy();b[1600:]=rng.normal(size=1600)
  y=[]
  for x in [a,b]:
   z=stft(x)[:,0];y.append(reconstruct(z,np.full((len(z),B),.7,np.float32)))
  self.assertLess(float(np.max(abs(y[0][:1600]-y[1][:1600]))),1e-7)
 def test_oracle_identity_and_features(self):
  x=np.random.default_rng(9).normal(size=(3200,2)).astype(np.float32);z=stft(x);g,w=target_mask(z,z);self.assertLess(float(np.max(abs(g[w>1e-9]-1))),1e-6);self.assertEqual(features(z).shape,(len(z),4*B))
if __name__=='__main__':unittest.main()
