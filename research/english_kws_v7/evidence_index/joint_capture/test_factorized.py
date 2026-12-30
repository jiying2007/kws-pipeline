import unittest,torch
from factorized import FactorizedHead,StudentHead,sparse_loss
class Tests(unittest.TestCase):
 def test_normalized(self):
  m=FactorizedHead();x=torch.randn(2,9,96);p,q,e=m(x);torch.testing.assert_close(p.exp().sum(-1),torch.ones(2,9));torch.testing.assert_close(p[...,1:].exp().sum(-1),e.sigmoid())
 def test_unknown(self):
  q=torch.randn(3,39,requires_grad=True);e=torch.randn(3,requires_grad=True);p,a,b=sparse_loss(q,e,torch.tensor([1,0,0]),torch.tensor([1,0,-1]));(p+a+b).backward();self.assertEqual(float(e.grad[2]),0);self.assertEqual(float(q.grad[2].abs().sum()),0)
 def test_extreme(self):
  m=FactorizedHead()
  with torch.no_grad():m.emit[-1].bias.fill_(1000)
  p,_,_=m(torch.zeros(1,96));self.assertTrue(torch.isfinite(p).all());torch.testing.assert_close(p.exp().sum(-1),torch.ones(1))
 def test_student(self):
  m=StudentHead();x=torch.randn(4,96);p,q,e=m(x);torch.testing.assert_close(p.exp().sum(-1),torch.ones(4));self.assertEqual(m.representation(x).shape,(4,96))
if __name__=='__main__':unittest.main()
