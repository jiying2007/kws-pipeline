import unittest
import torch
from pair_core import complete_pairs, paired_loss, LocalVB
class Test(unittest.TestCase):
 def test_group(self):
  rows=[dict(part='dev',family=0,source='p',carrier=c,role=r)for c in (0,1)for r in (0,1)]
  self.assertEqual(complete_pairs(rows,[True,False,True,True],'dev'),{(0,'p',1):(2,3)})
  with self.assertRaises(ValueError):complete_pairs(rows[:-1],[1]*3,'dev')
  with self.assertRaises(ValueError):complete_pairs(rows+[rows[0]],[1]*5,'dev')
 def test_loss(self):
  good=torch.tensor([[-2.,2.]],requires_grad=True);bad=-good
  self.assertLess(paired_loss(good,.5).item(),paired_loss(bad,.5).item())
  self.assertGreater(paired_loss(good+20,.5).item(),paired_loss(good,.5).item())
  paired_loss(good,.5).backward();self.assertGreater(good.grad[0,0].item(),0);self.assertLess(good.grad[0,1].item(),0)
 def test_independence(self):
  torch.manual_seed(8);m=LocalVB().eval();x=torch.randn(3,7,40)
  with torch.no_grad():torch.testing.assert_close(m(x)[0],m(x[:1])[0],atol=1e-6,rtol=1e-6)
if __name__=='__main__':unittest.main()
