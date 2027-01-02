import unittest,numpy as np,torch
from decompose import decompose,evaluate
from candidate import Identity
class Test(unittest.TestCase):
 def setUp(self):
    torch.manual_seed(1);self.a=torch.randn(7,39,5)-6;self.r=torch.randn_like(self.a)*3
 def test_mass(self):
    z,c=decompose(self.a,self.r);mass=torch.logsumexp(self.a,1)
    for m in (3,4):torch.testing.assert_close(torch.logsumexp(z[m],1),mass)
 def test_common_ranking(self):
    z,c=decompose(self.a,self.r);torch.testing.assert_close(z[2,:,0]-z[2,:,1],self.a[:,0]-self.a[:,1],atol=2e-6,rtol=1e-5)
 def test_relative_ranking(self):
    z,c=decompose(self.a,self.r);torch.testing.assert_close(z[3,:,0]-z[3,:,1],z[1,:,0]-z[1,:,1],atol=2e-6,rtol=1e-5)
 def test_zero(self):
    z,c=decompose(self.a,torch.zeros_like(self.a));torch.testing.assert_close(z,self.a.expand_as(z));torch.testing.assert_close(c,torch.zeros_like(c))
 def test_uniform_shift(self):
    z,c=decompose(self.a,torch.ones_like(self.a)*2);torch.testing.assert_close(z[1],z[2]);torch.testing.assert_close(z[3],self.a)
 def test_gather(self):
    m=Identity();torch.nn.init.normal_(m.m[-1].weight);lp=torch.log_softmax(torch.randn(37,40),-1).numpy()
    z,c,e,mass=evaluate(lp,[1,3,5],[16,24,32],[[1,2,3,4],[4,3,2,1]],m,torch.zeros(7),torch.ones(7))
    self.assertEqual(z.shape,(5,3,2))
if __name__=='__main__':unittest.main()
