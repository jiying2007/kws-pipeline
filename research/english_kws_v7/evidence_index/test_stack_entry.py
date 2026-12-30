import unittest,torch
from stack_entry import EntryResidual
class Tests(unittest.TestCase):
 def test_zero_and_budget(self):
  a=EntryResidual(torch.zeros(512),torch.ones(512));x=torch.randn(3,1,512)
  self.assertTrue(torch.equal(a(x),x));self.assertEqual(sum(p.numel()for p in a.parameters()),122880)
 def test_bound_and_gradient(self):
  a=EntryResidual(torch.zeros(512),torch.ones(512));x=torch.randn(3,1,512)
  a(x).square().mean().backward();self.assertGreater(float(a.up.weight.grad.abs().sum()),0.)
  with torch.no_grad():a.up.weight.fill_(5.)
  self.assertTrue(bool(((a(x)-x).abs()<=2.000001).all()))
 def test_guard(self):
  with self.assertRaises(ValueError):EntryResidual(torch.zeros(512),torch.zeros(512))
  with self.assertRaises(ValueError):EntryResidual(torch.zeros(512),torch.ones(512))(torch.ones(1,1,511))
if __name__=='__main__':unittest.main()
