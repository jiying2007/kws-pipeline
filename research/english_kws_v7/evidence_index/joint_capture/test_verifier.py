import unittest,torch
from verifier import Verifier,bag_logits
class Test(unittest.TestCase):
 def test_mask_padding(self):
  torch.manual_seed(1);x=torch.randn(3,5,102);q=torch.tensor([[1,2,3,0,0],[2,3,0,0,0],[1,3,4,5,6]]);g=torch.randn(3,8)
  for kind in ('score','global','ordered','ordered_aux'):
   m=Verifier(kind).eval();v=m(x,q,g);u=x.clone();u[q==0]=1000;torch.testing.assert_close(v,m(u,q,g))
 def test_bag_abstains(self):
  s=torch.tensor([[3.,100.],[100.,100.]]);v=torch.tensor([[True,False],[False,False]]);self.assertEqual(bag_logits(s,v).tolist(),[3,-30])
 def test_bag_very_negative_valid(self):
  s=torch.tensor([[-90.,100.]]);v=torch.tensor([[True,False]]);self.assertEqual(bag_logits(s,v).tolist(),[-90.])
 def test_ordered(self):
  torch.manual_seed(2);m=Verifier('ordered');x=torch.randn(1,4,102);q=torch.tensor([[1,2,3,4]]);g=torch.zeros(1,8);self.assertGreater(float(abs(m(x,q,g)-m(x.flip(1),q,g))),1e-6)
if __name__=='__main__':unittest.main()
