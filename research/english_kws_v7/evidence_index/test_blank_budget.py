import unittest,torch
from blank_budget import occupancy_loss
class T(unittest.TestCase):
 def test_pad(self):
  x=torch.randn((2,5,4),requires_grad=True);l,p,r=occupancy_loss(x.log_softmax(-1),torch.tensor([5,3]),torch.tensor([2,1]));l.backward();self.assertTrue(torch.isfinite(l));self.assertEqual(float(x.grad[1,3:].abs().max()),0.)
 def test_target(self):
  x=torch.zeros((1,10,4)).log_softmax(-1);l,p,r=occupancy_loss(x,torch.tensor([10]),torch.tensor([2]));self.assertAlmostEqual(float(p),.75);self.assertAlmostEqual(float(r),.4,places=6)
 def test_invalid(self):
  with self.assertRaises(ValueError):occupancy_loss(torch.zeros((1,2,3)),torch.tensor([2]),torch.tensor([3]))
if __name__=='__main__':unittest.main()
