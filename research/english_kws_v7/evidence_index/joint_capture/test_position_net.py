import unittest,torch
from position_net import PositionNet
class Test(unittest.TestCase):
 def setUp(self):torch.manual_seed(1280);torch.set_num_threads(1);self.m=PositionNet().eval();self.x=torch.rand(1,23,128);self.q=torch.tensor([[[1,7,2,0],[2,7,1,9]]])
 def test_prefix_and_positions(self):
  with torch.no_grad():
   s,g,p=self.m(self.x,self.q);b=self.x.clone();b[:,11:]=0;ss,gg,pp=self.m(b,self.q)
  self.assertEqual(p.shape,(1,2,23,5));self.assertLess(float((p[:,:,:11]-pp[:,:,:11]).abs().max()),1e-5);self.assertLess(float(p[:,:, :, :].exp().sum(-1).sub(1).abs().max()),1e-5);self.assertTrue((p[0,0,:,4]<-1000).all())
 def test_chunk(self):
  with torch.no_grad():
   a,h=self.m.encode_audio(self.x[:,:9]);b,h=self.m.encode_audio(self.x[:,9:],h);s,g,p,k=self.m.score_position(a,self.q);ss,gg,pp,k=self.m.score_position(b,self.q,k);_,_,ref=self.m(self.x,self.q)
  self.assertLess(float((torch.cat([p,pp],2)-ref).abs().max()),1e-5)
if __name__=='__main__':unittest.main()
