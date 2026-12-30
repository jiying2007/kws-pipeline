import unittest,torch
from query_net import QueryNet
class Tests(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(7);torch.set_num_threads(1);self.m=QueryNet().eval();self.x=torch.randn(1,29,128);self.q=torch.tensor([[[1,3,5,0],[5,3,1,0],[1,3,5,7]]])
 def test_prefix(self):
  with torch.no_grad():
   a,b=self.m(self.x,self.q);x=self.x.clone();x[:,15:]=torch.randn_like(x[:,15:]);c,d=self.m(x,self.q)
  self.assertLess(float((a[:,:,:15]-c[:,:,:15]).abs().max()),1e-6);self.assertLess(float((b[:,:,:15]-d[:,:,:15]).abs().max()),1e-6)
 def test_chunk(self):
  with torch.no_grad():
   a,_=self.m.encode_audio(self.x);s,m,_=self.m.score(a,self.q);a0,h=self.m.encode_audio(self.x[:,:11]);a1,h=self.m.encode_audio(self.x[:,11:],h);y,k,f=self.m.score(a0,self.q);z,l,f=self.m.score(a1,self.q,h=f)
  self.assertLess(float((s-torch.cat([y,z],2)).abs().max()),1e-6);self.assertLess(float((m-torch.cat([k,l],2)).abs().max()),1e-6)
 def test_query_order(self):
  with torch.no_grad():
   a,b=self.m(self.x,self.q);p=torch.tensor([2,0,1]);c,d=self.m(self.x,self.q[:,p])
  self.assertLess(float((c-a[:,p]).abs().max()),1e-6);self.assertLess(float((d-b[:,p]).abs().max()),1e-6)
 def test_blind(self):
  with torch.no_grad():
   a,b=self.m(self.x,self.q,ignore_query=True)
  self.assertTrue(torch.equal(a[:,0],a[:,1]));self.assertTrue(torch.equal(b[:,0],b[:,2]))
if __name__=='__main__':unittest.main()
