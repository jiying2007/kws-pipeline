import unittest,itertools,numpy as np
try:import torch
except ImportError:torch=None
if torch is not None:
 from segment_identity_objective import segment_nll,pooled_deltas
 from ctc_identity_residual import conditional_residual
@unittest.skipIf(torch is None,'torch required')
class SegIdentityTest(unittest.TestCase):
 def test_exact_padding(self):
  torch.manual_seed(8);s=torch.randn(4,3,2,3,dtype=torch.double,requires_grad=True);a=s.detach().numpy()
  l=torch.tensor([4,2]);y=torch.tensor([[1,1],[2,0]]);k=torch.tensor([2,1]);res=segment_nll(s,l,y,k)
  for b,T,ref in [(0,4,(1,1)),(1,2,(2,))]:
   all=[]
   def rec(t,seq,v):
    if t==T:all.append((seq,v));return
    for d in range(1,min(3,T-t)+1):
     for c in range(3):rec(t+d,seq+((c,) if c else ()),v+a[t+d-1,d-1,b,c])
   rec(0,(),0.)
   z=np.logaddexp.reduce([v for _,v in all]);num=np.logaddexp.reduce([v for q,v in all if q==ref])
   self.assertAlmostEqual(float(res[b].detach()),z-num,places=10)
  res.sum().backward();self.assertTrue(torch.isfinite(s.grad).all());self.assertEqual(float(s.grad[2:,:,1].abs().max()),0)
 def test_pool_identity(self):
  x=torch.arange(12,dtype=torch.double).reshape(4,1,3);p=pooled_deltas(x,3)
  for t in range(1,5):
   for d in range(1,min(3,t)+1):self.assertTrue(torch.equal(p[t-1,d-1],x[t-d:t].mean(0)))
  base=torch.randn(4,3,1,4,dtype=torch.double);delta=p.clone().requires_grad_()
  a=conditional_residual(base,delta);self.assertTrue(torch.allclose(a[...,0],base.log_softmax(-1)[...,0]))
if __name__=='__main__':unittest.main()
