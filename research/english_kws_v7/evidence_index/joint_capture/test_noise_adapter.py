import unittest,torch
from noise_adapter import NoiseAdapter
from factorized import FactorizedHead
class Test(unittest.TestCase):
 def test_exact_identity(self):
  torch.manual_seed(4);m=NoiseAdapter();b=FactorizedHead();m.head.load_state_dict(b.state_dict());x=torch.randn(3,9,96);p,q,e,z=m(x);self.assertTrue(torch.equal(z,x));self.assertTrue(torch.equal(p,b(x)[0]))
 def test_prefix(self):
  m=NoiseAdapter();x=torch.randn(2,9,96);torch.testing.assert_close(m(x)[0][:,:5],m(x[:,:5])[0])
if __name__=='__main__':unittest.main()
