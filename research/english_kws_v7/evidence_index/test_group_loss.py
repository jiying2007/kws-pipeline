import torch,unittest
from group_loss import group_loss,active_masks
def make(manner):
 y=torch.zeros((1,len(manner),22))
 for i,m in enumerate(manner):y[0,i,m]=1;y[0,i,9]=1;y[0,i,12]=1;y[0,i,15]=1;y[0,i,21]=1
 return y
class GroupLossTests(unittest.TestCase):
 def test_activation(self):
  y=make([0,4,8]);m=torch.ones((1,3),dtype=torch.bool);a=active_masks(y,m);self.assertEqual([int(x.sum())for x in a],[3,1,1,1,2])
 def test_dormant_gradient(self):
  y=make([0,4,8]);m=torch.ones((1,3),dtype=torch.bool);x=torch.zeros_like(y,requires_grad=True);l,_=group_loss(x,y,m);l.backward();self.assertEqual(float(x.grad[0,0,9:].abs().sum()),0);self.assertEqual(float(x.grad[0,2,15:20].abs().sum()),0);self.assertEqual(float(x.grad[0,1,9:15].abs().sum()),0)
 def test_unknown_manner(self):
  y=make([8]);y[0,0,:9]=1/9;m=torch.ones((1,1),dtype=torch.bool);x=torch.zeros_like(y,requires_grad=True);l,c=group_loss(x,y,m);l.backward();self.assertEqual(c,[0]*5);self.assertEqual(float(x.grad.abs().sum()),0)
 def test_empty(self):
  y=torch.zeros((1,2,22));x=torch.zeros_like(y,requires_grad=True);m=torch.zeros((1,2),dtype=torch.bool);l,c=group_loss(x,y,m);l.backward();self.assertEqual(c,[0]*5)
 def test_invalid(self):
  y=make([4]);y[0,0,15]=.5;m=torch.ones((1,1),dtype=torch.bool)
  with self.assertRaises(ValueError):active_masks(y,m)
if __name__=='__main__':unittest.main()
