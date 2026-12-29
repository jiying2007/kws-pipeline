import unittest,torch
from four_path_competition import four_path_loss
class FourPathCompetitionTests(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(9);self.x=torch.randn(2,12,6,requires_grad=True);self.n=torch.tensor([12,10]);self.q=[[(1,2,3),(1,2,4),(3,),(4,)]]*2;self.roles=torch.tensor([0,3])
 def test_vs_separate_exact_ctc(self):
  lp=self.x.log_softmax(-1);a,b,w=four_path_loss(lp,self.n,self.q,self.roles);cost=[]
  for i in range(2):
   cost.append(torch.stack([torch.nn.functional.ctc_loss(lp[i:i+1].transpose(0,1),torch.tensor(p),self.n[i:i+1],torch.tensor([len(p)]),reduction='none')[0]for p in self.q[i]]))
  c=torch.stack(cost);i=torch.arange(2);d=torch.tensor([3,1])
  self.assertTrue(torch.allclose(a,(c[i,self.roles]/d).mean()));self.assertTrue(torch.allclose(b,torch.nn.functional.cross_entropy(-c,self.roles)));self.assertTrue(torch.equal(w,(-c).argmax(1)))
  (a+.4*b).backward();self.assertTrue(torch.isfinite(self.x.grad).all())
 def test_fail_closed(self):
  lp=self.x.log_softmax(-1)
  with self.assertRaises(ValueError):four_path_loss(lp,self.n,[[self.q[0][0]]*4]*2,self.roles)
  with self.assertRaises(ValueError):four_path_loss(lp,torch.tensor([1,1]),self.q,self.roles)
  with self.assertRaises(ValueError):four_path_loss(lp,self.n,self.q,torch.tensor([4,0]))
if __name__=='__main__':unittest.main()
