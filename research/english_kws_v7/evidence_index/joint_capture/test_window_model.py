import unittest
import numpy as np,torch
from window_model import *
class Contract(unittest.TestCase):
 def test_window_exact_prefix(self):
  x=np.arange(300*3,dtype=np.float32).reshape(300,3)
  a=pooled_windows(x,[31,75],[24,56]);b=pooled_windows(x[:76],[31,75],[24,56]);self.assertTrue(np.array_equal(a,b))
  z=x[8:32].reshape(8,3,3).mean(1);self.assertTrue(np.array_equal(a[0],z))
 def test_future_invalid(self):
  with self.assertRaises(ValueError):pooled_windows(np.ones((20,3)),[19],[24])
 def test_joint(self):
  a=torch.tensor([-20.,0.,10.],requires_grad=True);s=torch.tensor([10.,0.,-20.],requires_grad=True);z=speech_match_logit(a,s)
  torch.testing.assert_close(torch.sigmoid(z),torch.sigmoid(a)*torch.sigmoid(s));z.sum().backward();self.assertTrue(torch.isfinite(a.grad).all())
 def test_masks(self):
  a=torch.tensor([[1.,3.,99.],[2.,1.,99.]],requires_grad=True);p=torch.tensor([[True,False,False],[False,True,False]]);v=torch.tensor([[True,True,False],[True,True,False]])
  l=multi_positive_nce(a,p,v);l.backward();self.assertTrue(torch.all(a.grad[:,-1]==0));self.assertGreater(l.item(),0)
 def test_audio_text(self):
  torch.manual_seed(3);m=WindowMatch();x=torch.randn(2,8,96);q=torch.tensor([[1,2,0],[3,4,5]])
  a,s=m.audio(x);z=m.score(a,s,m.text(q));self.assertEqual(z.shape,(2,2));self.assertTrue(torch.isfinite(z).all())
if __name__=='__main__':unittest.main()
