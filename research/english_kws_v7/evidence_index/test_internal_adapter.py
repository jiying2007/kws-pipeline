import unittest
import torch
from torch import nn
from internal_adapter import InternalAdapters,folded_weight
class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        self.m=nn.Sequential(nn.Linear(5,6),nn.Tanh(),nn.Linear(6,4)).eval().requires_grad_(False)
        self.x=torch.randn(3,2,5)
    def test_zero_and_disable(self):
        y=self.m(self.x);a=InternalAdapters(self.m,['0','2'],2)
        self.assertTrue(torch.equal(y,self.m(self.x)))
        with torch.no_grad():a.adapters[0].up.weight.fill_(0.5)
        self.assertFalse(torch.equal(y,self.m(self.x)))
        a.active=False;self.assertTrue(torch.equal(y,self.m(self.x)))
        a.close();a.active=True;self.assertTrue(torch.equal(y,self.m(self.x)))
    def test_gradient_only_adapter(self):
        a=InternalAdapters(self.m,['0','2'],2);self.m(self.x).square().sum().backward()
        self.assertTrue(all(p.grad is None for p in self.m.parameters()))
        self.assertTrue(all(p.grad is not None for p in a.parameters()))
        self.assertGreater(float(a.adapters[0].up.weight.grad.abs().sum()),0.)
        a.close()
    def test_weight_replay(self):
        a=InternalAdapters(self.m,['0','2'],2)
        with torch.no_grad():a.adapters[-1].up.weight.fill_(.25)
        y=self.m(self.x);s={k:v.detach().clone() for k,v in a.state_dict().items()};a.close()
        b=InternalAdapters(self.m,['0','2'],2);b.load_state_dict(s)
        self.assertTrue(torch.equal(y,self.m(self.x)));b.close()
    def test_fold_matches_and_preserves_original(self):
        a=InternalAdapters(self.m,['0'],2)
        original=self.m[0].weight.detach().clone()
        with torch.no_grad():a.adapters[0].up.weight.fill_(.3)
        y=self.m(self.x)
        w=folded_weight(self.m[0],a.adapters[0]);a.active=False
        self.assertTrue(torch.equal(original,self.m[0].weight))
        self.m[0].weight=nn.Parameter(w,requires_grad=False)
        self.assertTrue(torch.allclose(y,self.m(self.x),atol=1e-6))
        a.close()
    def test_noncausal_teacher_not_runtime(self):
        a=InternalAdapters(self.m,['0','2'],2);self.assertEqual(sum(p.numel() for p in a.parameters()),2*(5+6+6+4));a.close()
if __name__=='__main__':unittest.main()
