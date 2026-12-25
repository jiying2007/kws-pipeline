import unittest
import torch
from torch import nn
from torch.nn import functional as F
from full_phone_ctc import ExpandedHead,phrase_ctc
class T(unittest.TestCase):
 def test_extension(self):
  base=nn.Linear(4,3);x=torch.randn(2,5,4);m=ExpandedHead(base,2)
  self.assertTrue(torch.equal(m(x)[...,:3],base(x)));self.assertTrue(torch.equal(m(x)[...,3:],torch.full((2,5,2),-12.)))
 def test_marginal(self):
  x=torch.randn(5,1,4,dtype=torch.float64,requires_grad=True);lp=x.log_softmax(-1);l=torch.tensor([5]);p=[[(1,2),(2,3)]]
  a=phrase_ctc(lp,l,p)
  s=torch.stack([F.ctc_loss(lp,torch.tensor(path),l,torch.tensor([len(path)]),reduction='sum') for path in p[0]])
  self.assertTrue(torch.allclose(a,(-torch.logsumexp(-s,0)+torch.log(torch.tensor(2.,dtype=torch.float64)))/2))
  a.backward();self.assertTrue(torch.isfinite(x.grad).all())
 def test_unsplittable_double_phone(self):
  # Four equiprobable {blank,A} frames. Exactly five CTC paths collapse to AA.
  # A naive sum over independent word split positions double-counts mass.
  lp=torch.full((4,1,2),-torch.log(torch.tensor(2.,dtype=torch.float64)).item(),dtype=torch.float64)
  loss=phrase_ctc(lp,torch.tensor([4]),[[(1,1)]])
  self.assertAlmostEqual(float(torch.exp(-2*loss)),5/16,places=12)
 def test_reject(self):
  lp=torch.randn(2,1,4).log_softmax(-1)
  for p in [[[(1,1)]],[[(1,),(1,)]],[[(0,)]]]:
   with self.assertRaises(ValueError):phrase_ctc(lp,torch.tensor([2]),p)
if __name__=='__main__':unittest.main()
