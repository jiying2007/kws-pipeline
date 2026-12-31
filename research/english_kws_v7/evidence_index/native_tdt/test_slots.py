import unittest,numpy as np,torch
from train import Slots,pool4,standardize
from native import fbank
class Tests(unittest.TestCase):
 def test_phase_slots(self):
  m=Slots(3,4,4);x=torch.ones(2,5,3);a=m(x);self.assertEqual(tuple(a.shape),(2,20,4));self.assertTrue(torch.equal(a[:,:,0],torch.full((2,20),2.5)))
  loss=a[0,:3,1].sum();loss.backward();g=m.fc.weight.grad.reshape(4,4,3)
  self.assertTrue((g[:3,1]!=0).all());self.assertTrue((g[3,1]==0).all())
 def test_pool_tails(self):
  x=np.arange(15,dtype=np.float32).reshape(5,3);p=pool4(x);self.assertEqual(p.shape,(2,3));np.testing.assert_array_equal(p[-1],x[-1])
 def test_train_only(self):
  a={'x':np.ones((2,3),np.float32),'z':np.ones((2,3),np.float32)*1e9};mu,sd=standardize(a,[dict(id='x')]);np.testing.assert_array_equal(mu,np.ones(3,np.float32));self.assertTrue(np.all(sd>=1e-5))
 def test_fbank_silence(self):
  x=fbank(np.zeros(1600,np.int16));self.assertEqual(x.shape,(10,128));self.assertTrue(np.isfinite(x).all());self.assertTrue(np.max(abs(x))<.1)
if __name__=='__main__':unittest.main()
