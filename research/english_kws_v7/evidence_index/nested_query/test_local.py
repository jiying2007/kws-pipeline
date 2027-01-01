import unittest,numpy as np,torch
from local_data import targets
from local_model import Local
class Tests(unittest.TestCase):
 def test_targets(self):
  m=[(1000,1400,3),(1400,1800,5)];a=targets(m,20,640);b=targets(m,20,0);np.testing.assert_allclose(a.sum(1),1);np.testing.assert_allclose(b.sum(1),1);self.assertTrue(((a>0).sum(1)>1).any());self.assertEqual(b[0,39],1)
 def test_prefix(self):
  torch.manual_seed(1);torch.set_num_threads(1);m=Local().eval();x=torch.randn(1,100,40)
  with torch.no_grad():self.assertTrue(torch.allclose(m(x)[:,:45],m(x[:,:45]),atol=1e-5,rtol=1e-5))
if __name__=='__main__':unittest.main()
