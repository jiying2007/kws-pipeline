import unittest
import torch
from track_net import TrackNet,assignment_loss
class TestTracks(unittest.TestCase):
 def test_swap(self):
  c=torch.tensor([[[1.,8.],[8.,1.]],[[8.,1.],[1.,8.]]])
  l,p=assignment_loss(c);self.assertEqual(l,1);self.assertEqual(p.tolist(),[False,True]);self.assertEqual(assignment_loss(c.flip(-1))[0],l)
 def test_no_switch(self):
  c=torch.tensor([[[1.,10.],[10.,1.]],[[10.,1.],[1.,10.]]]).sum(0,keepdim=True)
  self.assertEqual(assignment_loss(c)[0],11)
 def test_prefix_chunk(self):
  torch.manual_seed(3);m=TrackNet().eval();x=torch.randn(2,39,128)
  with torch.no_grad():
   a,b,_=m(x);c,d,s=m(x[:,:17]);e,f,_=m(x[:,17:],s)
   torch.testing.assert_close(a[:,:,:17],c);torch.testing.assert_close(a[:,:,17:],e);torch.testing.assert_close(b[:,:,17:],f)
   torch.testing.assert_close(a.exp().sum(-1),torch.ones_like(b))
if __name__=='__main__':unittest.main()
