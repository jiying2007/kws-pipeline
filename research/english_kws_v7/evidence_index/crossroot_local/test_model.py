import unittest,torch
from local_model import Local
from train import cross_loss
class Tests(unittest.TestCase):
 def test_prefix(self):
  torch.manual_seed(1340);torch.set_num_threads(1);m=Local().eval();x=torch.randn(1,80,40)
  with torch.no_grad():self.assertTrue(torch.allclose(m(x)[:,:40],m(x[:,:40]),atol=1e-5))
 def test_contrast(self):
  h=torch.zeros(2,8,3);h[:,0:4,0]=1;h[:,4:,1]=1;y=torch.zeros(2,8,40);y[:,:4,0]=1;y[:,4:,1]=1
  good=cross_loss(h,y,['piper','kitten']);h[1]=h[1].flip(0);bad=cross_loss(h,y,['piper','kitten']);self.assertLess(float(good),float(bad))
if __name__=='__main__':unittest.main()
