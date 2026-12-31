import unittest,torch
from factor_loss import components,reduce_factor
class Tests(unittest.TestCase):
    def test_chain(self):
        torch.manual_seed(1);t=torch.randn(2,5,7,dtype=torch.float64).log_softmax(-1);s=torch.randn(2,5,7,dtype=torch.float64,requires_grad=True);p=s.log_softmax(-1);m,i=components(t,p)
        self.assertTrue(torch.allclose(m+i,(t.exp()*(t-p)).sum(-1),atol=1e-12))
        mask=torch.tensor([[True,True,False,False,False],[True,True,True,False,False]])
        j=reduce_factor(t,p,mask,'joint')
        self.assertTrue(torch.allclose(j,reduce_factor(t,p,mask,'mass')+reduce_factor(t,p,mask,'identity')))
        j.backward();self.assertTrue(torch.isfinite(s.grad).all());self.assertTrue((s.grad[~mask]==0).all())
    def test_empty(self):
        t=torch.randn(2,5,7).log_softmax(-1);s=torch.randn(2,5,7,requires_grad=True);loss=reduce_factor(t,s.log_softmax(-1),torch.zeros(2,5,dtype=torch.bool),'joint');self.assertEqual(float(loss.detach()),0);loss.backward();self.assertTrue((s.grad==0).all())
    def test_wrong(self):
        t=torch.randn(2,5,7).log_softmax(-1)
        with self.assertRaises(ValueError):reduce_factor(t,t,torch.ones(2,5,dtype=torch.bool),'typo')
if __name__=='__main__':unittest.main()
