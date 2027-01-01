"""Causal dense phone evidence model, independent of query or true word identity."""
import torch
from torch import nn
from torch.nn import functional as F
PHONES='AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH'.split()
class Block(nn.Module):
 def __init__(self,n,d):
  super().__init__();self.d=d;self.dw=nn.Conv1d(n,n,3,dilation=d,groups=n);self.pw=nn.Conv1d(n,n,1);self.norm=nn.LayerNorm(n)
 def forward(self,x):return x+F.relu(self.norm(self.pw(self.dw(F.pad(x,(2*self.d,0)))).transpose(1,2)).transpose(1,2))
class Local(nn.Module):
 def __init__(self,n=48):
  super().__init__();self.inp=nn.Conv1d(40,n,1);self.blocks=nn.Sequential(*(Block(n,d)for d in (1,2,4,8)));self.out=nn.Linear(n,40)
 def forward(self,x,return_hidden=False):
  h=self.blocks(F.relu(self.inp(x.transpose(1,2)))).transpose(1,2);z=self.out(h)
  return (z,h) if return_hidden else z
