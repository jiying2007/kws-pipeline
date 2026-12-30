"""Matched-capacity input residual before actual final ZIPA stack."""
import torch
from torch import nn
class EntryResidual(nn.Module):
 def __init__(self,mean,std,rank=120):
  super().__init__()
  if mean.shape!=(512,) or std.shape!=(512,) or (std<=0).any():raise ValueError('invalid norm')
  self.register_buffer('mean',mean.clone());self.register_buffer('std',std.clone())
  self.down=nn.Linear(512,rank,bias=False);self.up=nn.Linear(rank,512,bias=False);nn.init.zeros_(self.up.weight)
 def forward(self,x):
  if x.ndim!=3 or x.shape[-1]!=512:raise ValueError('bad final-stack input')
  return x+2*torch.tanh(self.up(self.down((x-self.mean)/self.std)))*self.std
