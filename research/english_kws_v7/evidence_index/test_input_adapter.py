import unittest,torch
from input_adapter import Correction,Surrogate
class Tests(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(1);torch.manual_seed(3);self.x=torch.randn(1,96,80);self.m=Correction(torch.zeros(80),torch.ones(80))
 def test_zero_init(self):self.assertTrue(torch.equal(self.m(self.x),self.x))
 def test_causal_after_training(self):
  torch.nn.init.normal_(self.m.out.weight,std=.02)
  a=self.m(self.x);b=self.m(self.x[:,:61])
  self.assertLess(float((a[:,:61]-b).abs().max()),1e-5)
 def test_bounded(self):
  torch.nn.init.normal_(self.m.out.weight,std=3)
  self.assertLessEqual(float((self.m(self.x)-self.x).abs().max()),8.00001)
 def test_surrogate_mask(self):
  m=Surrogate(torch.zeros(80),torch.ones(80));n=torch.tensor([61]);a=m(self.x,n);b=m(self.x[:,:61],n)
  self.assertEqual(b.shape[1],(61-7)//2);self.assertLess(float((a[:,:b.shape[1]]-b).abs().max()),1e-5)
if __name__=='__main__':unittest.main()
