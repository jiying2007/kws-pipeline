import torch
from torch import nn
from torch.nn import functional as F
class Block(nn.Module):
 def __init__(self,n,d):
  super().__init__();self.d=d;self.dw=nn.Conv1d(n,n,3,dilation=d,groups=n);self.pw=nn.Conv1d(n,n,1);self.norm=nn.LayerNorm(n)
 def forward(self,x):
  z=self.pw(self.dw(F.pad(x,(2*self.d,0))));z=self.norm(z.transpose(1,2)).transpose(1,2);return x+F.relu(z)
class CausalAux(nn.Module):
 def __init__(self,width=48):
  super().__init__();self.inp=nn.Conv1d(49,width,1);self.blocks=nn.Sequential(*(Block(width,d)for d in (1,2,4,8,16)));self.own=nn.Conv1d(width,1,1);self.pres=nn.Conv1d(width,1,1)
 def forward(self,x,q):
  # x (B,T,40), q (B,9), no inferred whole-utterance statistics.
  z=torch.cat((x,q[:,None,:].expand(-1,x.shape[1],-1)),-1).transpose(1,2);z=self.blocks(F.relu(self.inp(z)));return torch.cat((self.own(z),self.pres(z)),1).transpose(1,2)
