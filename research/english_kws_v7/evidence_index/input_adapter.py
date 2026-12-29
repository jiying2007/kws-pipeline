"""Causal feature correction before frozen recognition graph. Training surrogate is not the graph."""
import torch
from torch import nn
import torch.nn.functional as F
class Correction(nn.Module):
 def __init__(self,mean,std):
  super().__init__();self.register_buffer('mean',mean);self.register_buffer('std',std)
  self.inp=nn.Conv1d(80,96,1);self.layers=nn.ModuleList(nn.Conv1d(96,96,3,dilation=d) for d in (1,2,4,8));self.out=nn.Conv1d(96,80,1)
  nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
 def forward(self,x):
  z=self.inp(((x-self.mean)/self.std).transpose(1,2))
  for d,l in zip((1,2,4,8),self.layers):
   z=z+F.silu(l(F.pad(z,(2*d,0))))
  return x+8*torch.tanh(self.out(z).transpose(1,2))
class Surrogate(nn.Module):
 def __init__(self,mean,std):
  super().__init__();self.register_buffer('mean',mean);self.register_buffer('std',std)
  self.inp=nn.Conv1d(80,128,1);self.layers=nn.ModuleList(nn.Conv1d(128,128,3,padding=d,dilation=d) for d in (1,2,4,8,16));self.out=nn.Conv1d(128,127,1)
 def forward(self,x,n):
  mask=(torch.arange(x.shape[1],device=x.device)[None,:]<n[:,None])[:,None,:]
  z=self.inp(((x-self.mean)/self.std).transpose(1,2))*mask
  for l in self.layers:z=(z+F.silu(l(z)))*mask
  return F.log_softmax(self.out(z)[:,:,4:4+2*((x.shape[1]-7)//2):2].transpose(1,2),-1)
